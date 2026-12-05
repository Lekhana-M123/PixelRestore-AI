export function resolveFilteredIndex(index, labels, digitFilter) {
  const boundedIndex = Math.max(0, Math.min(labels.length - 1, Number(index)));
  if (digitFilter === "All" || digitFilter === null || digitFilter === undefined) {
    return boundedIndex;
  }
  if (labels[boundedIndex] === Number(digitFilter)) return boundedIndex;

  let nearest = -1;
  let distance = Number.POSITIVE_INFINITY;
  labels.forEach((label, candidate) => {
    if (label === Number(digitFilter)) {
      const candidateDistance = Math.abs(candidate - boundedIndex);
      if (candidateDistance < distance) {
        nearest = candidate;
        distance = candidateDistance;
      }
    }
  });
  if (nearest < 0) throw new Error(`No test images found for digit ${digitFilter}.`);
  return nearest;
}

export const SECTION_ROUTES = {
  Studio: "/",
  Reconstruction: "/reconstruction",
  "Model Lab": "/model-lab",
  Performance: "/performance",
  Experiments: "/experiments",
  About: "/about",
};

export function sectionToPath(section) {
  return SECTION_ROUTES[section] ?? "/";
}

export function pathToSection(pathname) {
  const normalized = String(pathname || "/")
    .trim()
    .toLowerCase()
    .replace(/\/+$/, "") || "/";
  for (const [section, route] of Object.entries(SECTION_ROUTES)) {
    if (route === normalized) return section;
  }
  return "Studio";
}

export function formatMetric(value, digits = 4) {
  if (value === undefined) {
    return "—";
  }
  if (value === null || !Number.isFinite(Number(value))) {
    return "∞";
  }
  return Number(value).toFixed(digits);
}

export function buildHistogram(values, bins = 36) {
  if (values.length === 0) return [];
  const finiteValues = values.filter((row) => Number.isFinite(row.value));
  if (finiteValues.length === 0) return [];

  let minimum = Math.min(...finiteValues.map((row) => row.value));
  let maximum = Math.max(...finiteValues.map((row) => row.value));
  if (minimum === maximum) {
    minimum -= 0.5;
    maximum += 0.5;
  }
  const width = (maximum - minimum) / bins;
  const result = Array.from({ length: bins }, (_, index) => ({
    range: minimum + (index + 0.5) * width,
    "Noisy input": 0,
    "AI reconstructed": 0,
  }));
  finiteValues.forEach(({ value, stage }) => {
    const index = Math.min(bins - 1, Math.floor((value - minimum) / width));
    if (stage in result[index]) result[index][stage] += 1;
  });
  return result;
}
