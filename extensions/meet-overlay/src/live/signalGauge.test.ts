import { describe, expect, it } from "vitest";
import type { LiveSignalScore } from "../types/liveApi";
import { arcPoint, describeGauge } from "./signalGauge";

const base: LiveSignalScore = {
  score_kind: "uncalibrated_delivery_signal",
  calibrated: false,
  status: "waiting",
  current: null,
  answers: [],
  note: "Delivery compared with this candidate's own answers. Not a probability of AI use.",
};

describe("describeGauge", () => {
  it("waits with needle at 0 when there is no signal", () => {
    for (const s of [undefined, null, base]) {
      const vm = describeGauge(s);
      expect(vm.tone).toBe("waiting");
      expect(vm.needle).toBe(0);
      expect(vm.scoreText).toBe("–");
    }
    expect(describeGauge(base).waitingText).toBe("Waiting for the first answer");
  });

  it("explains it is building the candidate's baseline", () => {
    const vm = describeGauge({
      ...base,
      answers: [{ answer_index: 0, start_seconds: 0, end_seconds: 5, status: "waiting", reason: "building_baseline" }],
    });
    expect(vm.waitingText).toMatch(/usual delivery from substantive answers \(1\/4 answers\)/);
  });

  it("never moves the needle for a non-scored status even if a score leaks through", () => {
    const vm = describeGauge({
      ...base,
      status: "waiting",
      current: { answer_index: 0, start_seconds: 0, end_seconds: 5, status: "scored", score: 8, band: "high" },
    });
    expect(vm.needle).toBe(0);
  });

  it("shows score, band and top reasons", () => {
    const vm = describeGauge({
      ...base,
      status: "scored",
      current: {
        answer_index: 4, start_seconds: 40, end_seconds: 60, status: "scored", score: 7, band: "high",
        contributions: [
          { signal: "long_pauses_per_100_words", label: "fewer long pauses than usual", weight: 0.35,
            value: 0, self_median: 12.5, strength: 1, points: 3.15 },
          { signal: "words_per_minute", label: "faster speech than usual", weight: 0.3,
            value: 120, self_median: 150, strength: 0, points: 0 },
        ],
      },
      answers: [
        { answer_index: 3, start_seconds: 20, end_seconds: 30, status: "scored", score: 2, band: "low" },
        { answer_index: 4, start_seconds: 40, end_seconds: 60, status: "scored", score: 7, band: "high" },
      ],
    });
    expect(vm.needle).toBe(7);
    expect(vm.bandLabel).toBe("High");
    expect(vm.reasons).toEqual(["fewer long pauses than usual (0 vs usual 13)"]);
    expect(vm.history.map((h) => h.score)).toEqual([2, 7]);
    expect(vm.note).toMatch(/never reject/);
  });
});

describe("arcPoint", () => {
  it("maps 0 to the left, 4.5 to the top and 9 to the right", () => {
    const [x0, y0] = arcPoint(0, 100, 100, 80);
    const [xm, ym] = arcPoint(4.5, 100, 100, 80);
    const [x9, y9] = arcPoint(9, 100, 100, 80);
    expect([Math.round(x0), Math.round(y0)]).toEqual([20, 100]);
    expect([Math.round(xm), Math.round(ym)]).toEqual([100, 20]);
    expect([Math.round(x9), Math.round(y9)]).toEqual([180, 100]);
  });
});
