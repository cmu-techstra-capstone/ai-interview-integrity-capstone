import { useState } from "react";
import type { LiveSignalScore } from "../types/liveApi";

/** Follow-up questions for the latest answer that scored "worth a second look" or higher. */
export function LiveFollowUp({ signal }: { signal?: LiveSignalScore | null }) {
  const [copied, setCopied] = useState<number | null>(null);
  const followup = signal?.followup;

  return (
    <section className="ii-section" aria-label="Suggested follow-up">
      <div className="ii-section-head">
        <h2>Suggested follow-up</h2>
        {followup && <span className="ii-pill ii-pill-muted">Answer {followup.answer_index + 1}</span>}
      </div>
      {!followup ? (
        <p className="ii-empty">Appears when an answer scores 4 or higher.</p>
      ) : (
        <>
          <p className="ii-meta">Why: {followup.reason}</p>
          <ol className="ii-followup-list">
            {followup.questions.map((q, i) => (
              <li key={q}>
                <span>{q}</span>
                <button
                  type="button"
                  className="ii-link-btn"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(q);
                      setCopied(i);
                      window.setTimeout(() => setCopied(null), 1500);
                    } catch {
                      setCopied(null);
                    }
                  }}
                >
                  {copied === i ? "Copied" : "Copy"}
                </button>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}
