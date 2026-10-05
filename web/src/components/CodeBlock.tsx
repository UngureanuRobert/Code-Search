import { useState } from "react";

import type { CodeHit } from "../api";
import { numberedLines } from "../format";

const PREVIEW_LINES = 16;

/** Source text with the line numbers it has in the file. Long blocks start folded. */
export function CodeBlock({ text, firstLine }: { text: string; firstLine: number }) {
  const [open, setOpen] = useState(false);
  const lines = numberedLines(text, firstLine);
  const folded = !open && lines.length > PREVIEW_LINES + 4;
  const shown = folded ? lines.slice(0, PREVIEW_LINES) : lines;
  return (
    <div className="code">
      <pre>
        {shown.map(([number, line]) => (
          <span className="line" key={number}>
            <span className="line-number">{number}</span>
            <span className="line-text">{line}</span>
            {"\n"}
          </span>
        ))}
      </pre>
      {folded && (
        <button type="button" className="link" onClick={() => setOpen(true)}>
          Show all {lines.length} lines
        </button>
      )}
    </div>
  );
}

interface CardProps {
  hit: CodeHit;
  /** Shown before the location, e.g. the source number in an answer. */
  label?: string;
  highlighted?: boolean;
  id?: string;
}

/** One search result: where it is, what it is, and the code itself. */
export function CodeCard({ hit, label, highlighted, id }: CardProps) {
  return (
    <article className={highlighted ? "card highlighted" : "card"} id={id}>
      <header>
        {label && <span className="badge strong">{label}</span>}
        <code className="location">
          {hit.path}:{hit.start_line}-{hit.end_line}
        </code>
        {hit.symbol && <span className="symbol">{hit.symbol}</span>}
        <span className="badge">{hit.kind}</span>
        <span className="muted score" title="Score given by the search mode used">
          {hit.score.toFixed(3)}
        </span>
      </header>
      <CodeBlock text={hit.text} firstLine={hit.start_line} />
    </article>
  );
}
