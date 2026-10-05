import type { StageTime } from "../api";
import { formatMs, stageShares } from "../format";

interface Props {
  timings: StageTime[];
  totalMs: number;
}

/** Where the time of one request went: a bar cut into stages, and the numbers under it. */
export function Timings({ timings, totalMs }: Props) {
  if (timings.length === 0) return null;
  const shares = stageShares(timings);
  return (
    <section className="timings" aria-label="Time per stage">
      <header>
        <strong>{formatMs(totalMs)}</strong> in total
      </header>
      <div className="timings-bar" role="img" aria-label="Share of the time taken by each stage">
        {shares.map((entry, index) => (
          <span
            key={entry.stage}
            className={`stage-${index % 9}`}
            style={{ flexGrow: Math.max(entry.percent, 0.5) }}
            title={`${entry.stage}: ${formatMs(entry.ms)}`}
          />
        ))}
      </div>
      <ul className="timings-legend">
        {shares.map((entry, index) => (
          <li key={entry.stage}>
            <span className={`dot stage-${index % 9}`} />
            {entry.stage} <span className="muted">{formatMs(entry.ms)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
