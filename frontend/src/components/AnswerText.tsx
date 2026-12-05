import { Fragment, type ReactNode } from "react";

import { splitCitations } from "../lib/citations";

type Props = {
  text: string;
  /** Called when a `[id]` marker is clicked. */
  onCite?: (id: number) => void;
  /** Ids that have a card; other markers render as plain, unlinked text. */
  available?: ReadonlySet<number>;
};

const LIST_ITEM = /^(\s*)(?:[-*•]|\d+[.)])\s+(.*)$/;

/**
 * Renders the model's light Markdown (paragraphs, nested bullets, **bold**,
 * pipe tables) as React elements -- never as HTML -- with citation markers
 * turned into buttons that point at the cited product's card.
 */
export function AnswerText({ text, onCite, available }: Props) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!;
    if (line.trim().startsWith("|")) {
      const rows: string[] = [];
      while (i < lines.length && lines[i]!.trim().startsWith("|")) rows.push(lines[i++]!.trim());
      i--;
      blocks.push(<Table key={`t${i}`} rows={rows} render={(cell) => inline(cell, onCite, available)} />);
      continue;
    }
    if (!line.trim()) continue;
    const item = LIST_ITEM.exec(line);
    if (item) {
      const depth = Math.floor(item[1]!.replace(/\t/g, "    ").length / 2);
      blocks.push(
        <div key={i} className="flex gap-2" style={{ paddingLeft: `${depth * 1.1}rem` }}>
          <span aria-hidden className="select-none text-slate-400">
            •
          </span>
          <span>{inline(item[2]!, onCite, available)}</span>
        </div>,
      );
    } else {
      blocks.push(<p key={i}>{inline(line, onCite, available)}</p>);
    }
  }
  return <div className="space-y-1.5 leading-relaxed">{blocks}</div>;
}

function inline(text: string, onCite?: (id: number) => void, available?: ReadonlySet<number>) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, index) => {
    const bold = part.startsWith("**") && part.endsWith("**") && part.length > 4;
    const content = (bold ? part.slice(2, -2) : part)
      .split(/(?<!\*)\*(?!\*)/)
      .join("");
    const nodes = splitCitations(content).map((segment, j) =>
      segment.kind === "text" ? (
        <Fragment key={j}>{segment.text}</Fragment>
      ) : (
        <Fragment key={j}>
          {segment.ids.map((id) => (
            <CiteMarker key={id} id={id} onCite={onCite} linked={!available || available.has(id)} />
          ))}
        </Fragment>
      ),
    );
    return bold ? <strong key={index}>{nodes}</strong> : <Fragment key={index}>{nodes}</Fragment>;
  });
}

function CiteMarker({ id, onCite, linked }: { id: number; onCite?: (id: number) => void; linked: boolean }) {
  if (!linked || !onCite) {
    return <sup className="mx-0.5 font-mono text-xs text-slate-500">[{id}]</sup>;
  }
  return (
    <button
      type="button"
      onClick={() => onCite(id)}
      aria-label={`Show source product ${id}`}
      className="mx-0.5 rounded bg-teal-50 px-1 align-super font-mono text-[0.7rem] font-semibold text-teal-700 ring-1 ring-teal-200 hover:bg-teal-100"
    >
      {id}
    </button>
  );
}

function Table({ rows, render }: { rows: string[]; render: (cell: string) => ReactNode }) {
  const cells = rows
    .filter((row) => !/^\|[\s:|-]+\|$/.test(row))
    .map((row) => row.replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim()));
  const [head, ...body] = cells;
  if (!head) return null;
  return (
    <div className="overflow-x-auto">
      <table className="my-1 min-w-full text-left text-sm">
        <thead>
          <tr>
            {head.map((cell, i) => (
              <th key={i} className="border-b border-slate-200 px-2 py-1 font-semibold">
                {render(cell)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, r) => (
            <tr key={r} className="odd:bg-slate-50">
              {row.map((cell, i) => (
                <td key={i} className="px-2 py-1">
                  {render(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
