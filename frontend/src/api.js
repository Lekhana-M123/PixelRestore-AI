const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...options.headers,
    },
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    throw new Error(payload?.detail || `Request failed (${response.status}).`);
  }
  return payload;
}

export function getBootstrap() {
  return request("/api/bootstrap");
}

export function getModelStatus() {
  return request("/api/model/status");
}

export function getDatasetSummary() {
  return request("/api/dataset/summary");
}

export function restoreImage(index, sigma, digitFilter = null, signal = undefined) {
  return request("/api/reconstruct", {
    method: "POST",
    body: JSON.stringify({ index, sigma, digit_filter: digitFilter }),
    ...(signal ? { signal } : {}),
  });
}

export function restoreBatch(indices, sigma) {
  return request("/api/reconstruct/batch", {
    method: "POST",
    body: JSON.stringify({ indices, sigma }),
  });
}

export function getProgression(digit) {
  return request(`/api/experiments/progression?digit=${digit}`);
}

export function getDistributions() {
  return request("/api/performance/distributions");
}

export function startTraining(settings) {
  return request("/api/training", {
    method: "POST",
    body: JSON.stringify(settings),
  });
}

export function getTrainingStatus(jobId) {
  return request(`/api/training/${encodeURIComponent(jobId)}`);
}
