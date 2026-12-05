import test from "node:test";
import assert from "node:assert/strict";
import { buildHistogram, formatMetric, resolveFilteredIndex } from "./domain.js";

test("filtered selection chooses the nearest matching index and keeps the lower tie", () => {
  const labels = [1, 0, 2, 0, 1];
  assert.equal(resolveFilteredIndex(2, labels, 0), 1);
  assert.equal(resolveFilteredIndex(2, labels, 1), 0);
  assert.equal(resolveFilteredIndex(2, labels, 2), 2);
  assert.equal(resolveFilteredIndex(4, labels, "All"), 4);
});

test("filtered selection rejects digits absent from the available labels", () => {
  assert.throws(() => resolveFilteredIndex(1, [1, 2], 8), /No test images/);
});

test("metric formatting represents an exact-match infinite PSNR safely", () => {
  assert.equal(formatMetric(null), "∞");
  assert.equal(formatMetric(0.123456, 3), "0.123");
});

test("histogram counts both stages without dropping the maximum value", () => {
  const bins = buildHistogram(
    [
      { stage: "Noisy input", value: 0 },
      { stage: "AI reconstructed", value: 1 },
    ],
    2,
  );
  assert.equal(bins.length, 2);
  assert.deepEqual(bins.map(({ "Noisy input": count }) => count), [1, 0]);
  assert.deepEqual(bins.map(({ "AI reconstructed": count }) => count), [0, 1]);
});
