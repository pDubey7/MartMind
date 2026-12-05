"""Vision-LLM extraction of structured product attributes from a listing image.

Two providers, selected by ``VISION_PROVIDER``, return the same validated
:class:`~app.schemas.ExtractedProduct` -- never free text that we would have to
regex:

``gemini`` *(default)*
    Gemini Flash with structured output (``response_mime_type=application/json``
    plus a ``response_schema``). Gemini's schema subset cannot express a free-form
    map, so specs travel as ``[{name, value}]`` and are folded back into a dict.
``anthropic``
    Claude via the Anthropic SDK's structured output
    (``client.beta.messages.parse(output_format=...)``).

Both map provider failures onto :class:`VisionExtractionError` with an HTTP
status: missing/rejected credentials 503, rate limits 429, upstream errors 502,
and unusable images 422.
"""

from __future__ import annotations

import base64
import logging
from typing import Final

import anthropic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings, get_settings
from app.schemas import ExtractedProduct
from app.services.taxonomy import CATEGORIES, CatalogCategory

logger = logging.getLogger(__name__)

#: Beta flag for the scalar `fallbacks="default"` form (routes by refusal category).
FALLBACK_BETA: Final = "server-side-fallback-2026-07-01"

SUPPORTED_MEDIA_TYPES: Final[frozenset[str]] = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)

SYSTEM_PROMPT: Final = (
    "You are a cataloguing assistant for an Indian B2B marketplace where suppliers "
    "list industrial and SME products for business buyers.\n\n"
    "You are shown one product listing image. Extract the product's catalog "
    "attributes into the provided schema.\n\n"
    "Rules:\n"
    "- Only report specifications you can actually see or confidently infer from the "
    "image. Do not invent model numbers, certifications, or dimensions.\n"
    "- Prices are in Indian Rupees (INR) and are per unit. Report a price or a minimum "
    "order quantity (MOQ) only if it is printed on the image; never estimate one.\n"
    f"- The category must be one of: {', '.join(CATEGORIES)}. If none fits, use "
    "'Other'; do not invent categories.\n"
    "- If the image is blurry, blank, a screenshot of unrelated content, shows many "
    "different products at once, or is otherwise not a catalogueable single product "
    "listing, set is_product_listing to false and explain why in unclear_reason. "
    "Do not guess a product in that case.\n"
    "- Set confidence to reflect how much of the extraction is grounded in the image."
)


class VisionExtractionError(RuntimeError):
    """Raised when the image cannot be turned into structured attributes.

    Carries an HTTP status so the API layer can map it without re-deciding.
    """

    def __init__(self, message: str, *, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


def _build_client(settings: Settings) -> anthropic.Anthropic:
    """Build an SDK client; an unset key still resolves an `ant auth login` profile."""
    if settings.anthropic_api_key:
        return anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return anthropic.Anthropic()


def sniff_image_type(data: bytes) -> str | None:
    """The media type from the file signature (magic bytes), or None if unknown."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_image(data: bytes, content_type: str | None, settings: Settings) -> str:
    """Validate size, declared type and file signature; return the real media type.

    Runs before any vision call, so a renamed PDF, an executable with an image
    content type, or an oversized photo costs no model quota. The type sent to
    the model is the *sniffed* one, never the client's claim.
    """
    if not data:
        raise VisionExtractionError("The uploaded image is empty.", status_code=400)
    if len(data) > settings.max_image_bytes:
        # The API reads at most limit + 1 bytes, so the true size is unknown here.
        limit_mb = settings.max_image_bytes / (1024 * 1024)
        raise VisionExtractionError(
            f"Image is larger than the {limit_mb:g} MB limit.", status_code=413
        )
    declared = (content_type or "").split(";")[0].strip().lower()
    if declared == "image/jpg":
        declared = "image/jpeg"
    supported = ", ".join(sorted(SUPPORTED_MEDIA_TYPES))
    generic = declared in ("", "application/octet-stream")
    if not generic and declared not in SUPPORTED_MEDIA_TYPES:
        raise VisionExtractionError(
            f"Unsupported image type {declared!r}. Supported: {supported}.", status_code=415
        )
    sniffed = sniff_image_type(data)
    if sniffed is None:
        raise VisionExtractionError(
            f"The file is not a valid image (its contents are not {supported}).",
            status_code=415,
        )
    if not generic and declared != sniffed:
        logger.info("Upload declared %s but is %s; using the real type", declared, sniffed)
    return sniffed


def extract_product_from_image(
    image_bytes: bytes,
    media_type: str,
    *,
    hint: str | None = None,
    settings: Settings | None = None,
) -> tuple[ExtractedProduct, str]:
    """Extract structured product attributes from a listing image.

    Returns the validated extraction and the model id that served the request.

    Raises:
        VisionExtractionError: the image is unusable, the model declined, or the
            upstream API failed. ``status_code`` carries the HTTP status to use.
    """
    cfg = settings or get_settings()
    instruction = "Extract the catalog attributes for this product listing image."
    if hint:
        instruction += f"\n\nSeller-supplied context (may be partial): {hint}"

    if cfg.vision_provider == "gemini":
        extraction, model_id = _extract_with_gemini(image_bytes, media_type, instruction, cfg)
    else:
        extraction, model_id = _extract_with_claude(image_bytes, media_type, instruction, cfg)

    if not extraction.is_product_listing:
        reason = (extraction.unclear_reason or "").strip()
        raise VisionExtractionError(
            "Could not read a product listing from this image"
            + (f": {reason}" if reason else ". Please upload a clearer photo of a single product."),
            status_code=422,
        )

    if not extraction.title.strip():
        raise VisionExtractionError(
            "The image did not yield a usable product title. Please upload a clearer photo.",
            status_code=422,
        )

    return extraction, model_id


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------


def _desc(field: str) -> str:
    return ExtractedProduct.model_fields[field].description or ""


class GeminiSpec(BaseModel):
    """One technical attribute; Gemini's schema subset has no free-form maps."""

    name: str = Field(description="snake_case attribute name, e.g. 'power' or 'material'.")
    value: str = Field(description="Attribute value as printed or confidently inferred.")


class GeminiExtraction(BaseModel):
    """Wire schema for Gemini structured output, folded into ``ExtractedProduct``.

    Every field is required (nullable where optional) because Gemini's response
    schema does not support defaults.
    """

    is_product_listing: bool = Field(description=_desc("is_product_listing"))
    unclear_reason: str | None = Field(description=_desc("unclear_reason"))
    title: str = Field(description=_desc("title"))
    #: An enum in the response schema: Gemini can only answer with a taxonomy value.
    category: CatalogCategory = Field(description=_desc("category"))
    description: str = Field(description=_desc("description"))
    specs: list[GeminiSpec] = Field(
        description=(
            "Technical attributes visible or confidently inferable from the image. "
            "Omit anything you cannot support from the image."
        )
    )
    suggested_price: float | None = Field(description=_desc("suggested_price"))
    moq: int | None = Field(description=_desc("moq"))
    confidence: float = Field(description=_desc("confidence"))

    def to_extracted(self) -> ExtractedProduct:
        return ExtractedProduct(
            is_product_listing=self.is_product_listing,
            unclear_reason=self.unclear_reason,
            title=self.title,
            category=self.category.value,
            description=self.description,
            specs={spec.name.strip(): spec.value.strip() for spec in self.specs if spec.name},
            suggested_price=self.suggested_price,
            moq=self.moq if self.moq is not None and self.moq >= 1 else None,
            confidence=min(1.0, max(0.0, self.confidence)),
        )


def _build_gemini_client(settings: Settings) -> genai.Client:
    if not settings.gemini_api_key:
        raise VisionExtractionError(
            "No Gemini credentials configured. Set GEMINI_API_KEY to enable image ingestion.",
            status_code=503,
        )
    return genai.Client(api_key=settings.gemini_api_key)


def _is_gemini_key_error(exc: genai_errors.APIError) -> bool:
    return exc.code in (401, 403) or (exc.code == 400 and "API_KEY_INVALID" in str(exc.details))


def _extract_with_gemini(
    image_bytes: bytes, media_type: str, instruction: str, cfg: Settings
) -> tuple[ExtractedProduct, str]:
    client = _build_gemini_client(cfg)
    model = cfg.gemini_vision_model
    try:
        response = client.models.generate_content(
            model=model,
            contents=[
                genai_types.Part.from_bytes(data=image_bytes, mime_type=media_type),
                instruction,
            ],
            config=genai_types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=GeminiExtraction,
                temperature=0.0,
            ),
        )
    except genai_errors.APIError as exc:
        if _is_gemini_key_error(exc):
            raise VisionExtractionError(
                "Gemini rejected the API key. Check GEMINI_API_KEY.", status_code=503
            ) from exc
        if exc.code == 429:
            raise VisionExtractionError(
                "The vision model is rate limited; please retry shortly.", status_code=429
            ) from exc
        if exc.code == 404:
            raise VisionExtractionError(
                f"Vision model {model!r} is not available to this key. "
                "Set GEMINI_VISION_MODEL to an available model.",
                status_code=503,
            ) from exc
        raise VisionExtractionError(
            f"Vision model request failed ({exc.code} {exc.status}).", status_code=502
        ) from exc
    except Exception as exc:  # noqa: BLE001 - transport errors come from the SDK's vendored httpx
        logger.exception("Gemini vision request failed")
        raise VisionExtractionError("Could not reach the Gemini API.", status_code=502) from exc

    candidate = response.candidates[0] if response.candidates else None
    finish = candidate.finish_reason if candidate else None
    if finish in (
        genai_types.FinishReason.SAFETY,
        genai_types.FinishReason.PROHIBITED_CONTENT,
        genai_types.FinishReason.BLOCKLIST,
    ) or (response.prompt_feedback and response.prompt_feedback.block_reason):
        logger.warning("Gemini declined the image (finish_reason=%s)", finish)
        raise VisionExtractionError(
            "The vision model declined to process this image. "
            "Please upload a plain product listing photo.",
            status_code=422,
        )

    parsed = response.parsed
    if not isinstance(parsed, GeminiExtraction):
        raise VisionExtractionError(
            "The vision model returned no structured output for this image.", status_code=502
        )
    try:
        extraction = parsed.to_extracted()
    except ValidationError as exc:
        raise VisionExtractionError(
            "The vision model returned an invalid extraction.", status_code=502
        ) from exc
    return extraction, response.model_version or model


# --------------------------------------------------------------------------
# Claude
# --------------------------------------------------------------------------


def _extract_with_claude(
    image_bytes: bytes, media_type: str, instruction: str, cfg: Settings
) -> tuple[ExtractedProduct, str]:
    client = _build_client(cfg)

    request_kwargs: dict[str, object] = {
        "model": cfg.vision_model,
        "max_tokens": cfg.vision_max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": base64.standard_b64encode(image_bytes).decode("utf-8"),
                        },
                    },
                    {"type": "text", "text": instruction},
                ],
            }
        ],
        "output_format": ExtractedProduct,
    }
    if cfg.vision_enable_fallbacks:
        # On a policy decline the API re-runs the same request on a fallback model
        # inside this same call, routed by refusal category.
        request_kwargs["betas"] = [FALLBACK_BETA]
        request_kwargs["fallbacks"] = "default"

    try:
        response = client.beta.messages.parse(**request_kwargs)  # type: ignore[arg-type]
    except anthropic.NotFoundError as exc:
        raise VisionExtractionError(
            f"Vision model {cfg.vision_model!r} is not available to this account.",
            status_code=502,
        ) from exc
    except anthropic.RateLimitError as exc:
        raise VisionExtractionError(
            "The vision model is rate limited; please retry shortly.", status_code=429
        ) from exc
    except anthropic.AuthenticationError as exc:
        raise VisionExtractionError(
            "Vision model credentials are missing or invalid. Set ANTHROPIC_API_KEY.",
            status_code=503,
        ) from exc
    except anthropic.APIStatusError as exc:
        raise VisionExtractionError(
            f"Vision model request failed ({exc.status_code}).", status_code=502
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise VisionExtractionError(
            "Could not reach the vision model API.", status_code=503
        ) from exc
    except TypeError as exc:
        # The SDK raises a bare TypeError at request time when no credential
        # resolves from the environment, an API key, or an `ant auth login` profile.
        if "authentication" in str(exc).lower():
            raise VisionExtractionError(
                "No Anthropic credentials configured. Set ANTHROPIC_API_KEY "
                "(or run `ant auth login`) to enable image ingestion.",
                status_code=503,
            ) from exc
        raise
    except anthropic.AnthropicError as exc:
        logger.exception("Unexpected Anthropic SDK error during vision extraction")
        raise VisionExtractionError(
            "The vision model request failed unexpectedly.", status_code=502
        ) from exc

    # A refusal means the whole chain (including any fallback) declined.
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None) if details else None
        logger.warning("Vision model refused the image (category=%s)", category)
        raise VisionExtractionError(
            "The vision model declined to process this image. "
            "Please upload a plain product listing photo.",
            status_code=422,
        )

    extraction = response.parsed_output
    if extraction is None:
        raise VisionExtractionError(
            "The vision model returned no structured output for this image.", status_code=502
        )

    return extraction, response.model
