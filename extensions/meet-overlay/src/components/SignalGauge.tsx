import type { LiveSignalScore } from "../types/liveApi";
import { arcPoint, describeGauge } from "../live/signalGauge";

const CX = 100;
const CY = 100;
const R = 78;
const STROKE = 16;

function arc(from: number, to: number): string {
  const [x1, y1] = arcPoint(from, CX, CY, R);
  const [x2, y2] = arcPoint(to, CX, CY, R);
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${R} ${R} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

// Band edges sit between integers so 0-3 / 4-5 / 6-9 each own whole numbers.
const BANDS = [
  { from: 0, to: 3.5, cls: "ii-gauge-low" },
  { from: 3.5, to: 5.5, cls: "ii-gauge-mid" },
  { from: 5.5, to: 9, cls: "ii-gauge-high" },
];

export function SignalGauge({ signal }: { signal?: LiveSignalScore | null }) {
  const vm = describeGauge(signal);
  const [nx, ny] = arcPoint(vm.needle, CX, CY, R - 18);
  return (
    <section className="ii-section ii-gauge" aria-label="Live signal score">
      <div className="ii-section-head">
        <h2>Signal score</h2>
        <span className="ii-info" tabIndex={0} title={vm.note} aria-label={vm.note}>
          i
        </span>
      </div>
      <div className="ii-gauge-body">
        <svg viewBox="0 0 200 118" role="img" aria-label={`Signal score ${vm.scoreText} of 9, ${vm.bandLabel}`}>
          {BANDS.map((b) => (
            <path key={b.cls} d={arc(b.from, b.to)} className={`ii-gauge-band ${b.cls}`} strokeWidth={STROKE} fill="none" />
          ))}
          {Array.from({ length: 10 }, (_, i) => {
            const [tx, ty] = arcPoint(i, CX, CY, R + 16);
            return (
              <text key={i} x={tx} y={ty + 3} className="ii-gauge-tick" textAnchor="middle">
                {i}
              </text>
            );
          })}
          <line x1={CX} y1={CY} x2={nx} y2={ny} className={`ii-gauge-needle ii-gauge-needle-${vm.tone}`} />
          <circle cx={CX} cy={CY} r={6} className={`ii-gauge-hub ii-gauge-needle-${vm.tone}`} />
        </svg>
        <div className="ii-gauge-readout">
          <span className={`ii-gauge-score ii-gauge-tone-${vm.tone}`}>{vm.scoreText}</span>
          <span className="ii-gauge-band-label">{vm.bandLabel}</span>
        </div>
      </div>
      {vm.waitingText && <p className="ii-meta" role="status">{vm.waitingText}</p>}
      {vm.reasons.length > 0 && (
        <ul className="ii-gauge-reasons" aria-label="Why this score">
          {vm.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
      {vm.history.length > 0 && (
        <ol className="ii-gauge-history" aria-label="Score per answer">
          {vm.history.map((h) => (
            <li key={h.index} title={`Answer ${h.index + 1}`} className={h.score === null ? "ii-gauge-history-wait" : ""}>
              {h.score === null ? "–" : h.score}
            </li>
          ))}
        </ol>
      )}
      <div className="ii-gauge-legend" aria-hidden="true">
        <span><i className="ii-swatch ii-swatch-low" />0–3 low</span>
        <span><i className="ii-swatch ii-swatch-mid" />4–5 second look</span>
        <span><i className="ii-swatch ii-swatch-high" />6–9 high</span>
      </div>
    </section>
  );
}
