"""Vision-LLM extraction of structured product attributes from a listing image.

The schema is enforced with Pydantic through the Anthropic SDK's structured
output support (``client.beta.messages.parse(output_format=...)``), so the model
returns a validated :class:`~app.schemas.ExtractedProduct` -- never free text
that we would have to regex.
"""

from __future__ import annotations

import base64
import logging
from typing import Final

import anthropic

from app.config import Settings, get_settings
from app.schemas import ExtractedProduct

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
    "- Prices are in Indian Rupees (INR) and are per unit.\n"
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


def validate_image(data: bytes, content_type: str | None, settings: Settings) -> str:
    """Validate size and media type, returning the normalized media type."""
    if not data:
        raise VisionExtractionError("The uploaded image is empty.", status_code=400)
    if len(data) > settings.max_image_bytes:
        limit_mb = settings.max_image_bytes / (1024 * 1024)
        raise VisionExtractionError(
            f"Image is {len(data) / (1024 * 1024):.1f} MB; the limit is {limit_mb:.0f} MB.",
            status_code=413,
        )
    media_type = (content_type or "").split(";")[0].strip().lower()
    if media_type == "image/jpg":
        media_type = "image/jpeg"
    if media_type not in SUPPORTED_MEDIA_TYPES:
        raise VisionExtractionError(
            f"Unsupported image type {media_type or 'unknown'!r}. "
            f"Supported: {', '.join(sorted(SUPPORTED_MEDIA_TYPES))}.",
            status_code=415,
        )
    return media_type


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
    client = _build_client(cfg)

    instruction = "Extract the catalog attributes for this product listing image."
    if hint:
        instruction += f"\n\nSeller-supplied context (may be partial): {hint}"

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
            status_code=500,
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

    return extraction, response.model
