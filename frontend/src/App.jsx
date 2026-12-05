import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  getBootstrap,
  getDatasetSummary,
  getDistributions,
  getModelStatus,
  getProgression,
  getTrainingStatus,
  restoreBatch,
  restoreImage,
  startTraining,
} from "./api.js";
import {
  buildHistogram,
  formatMetric,
  pathToSection,
  resolveFilteredIndex,
  sectionToPath,
} from "./domain.js";

const NAV_ITEMS = [
  "Studio",
  "Reconstruction",
  "Model Lab",
  "Performance",
  "Experiments",
  "About",
];

const COLORS = {
  navy: "#17243A",
  body: "#26354D",
  slate: "#65738A",
  coral: "#E56B5D",
  coralDark: "#D15648",
  sky: "#83B9D5",
  skyDark: "#4B89AC",
  chartSlate: "#7B8BA3",
  border: "#E5E7EB",
};

const number = (value, places = 4) =>
  Number.isFinite(Number(value)) ? Number(value).toFixed(places) : "—";

function metricDifference(value, baseline, places = 4) {
  if (!Number.isFinite(value) || !Number.isFinite(baseline)) return "—";
  const difference = value - baseline;
  return `${difference > 0 ? "+" : ""}${difference.toFixed(places)}`;
}

function ErrorNotice({ message }) {
  if (!message) return null;
  return (
    <div className="error-notice" role="alert">
      <strong>Something went wrong.</strong>
      <span>{message}</span>
    </div>
  );
}

function BrandMark() {
  return (
    <div className="brand-lockup">
      <svg
        aria-hidden="true"
        className="brand-symbol"
        viewBox="0 0 36 36"
        fill="none"
      >
        <rect width="36" height="36" rx="10" fill={COLORS.navy} />
        <rect x="7" y="7" width="6" height="6" rx="1.6" fill={COLORS.sky} opacity=".55" />
        <rect x="15" y="7" width="6" height="6" rx="1.6" fill={COLORS.sky} />
        <rect x="23" y="7" width="6" height="6" rx="1.6" fill={COLORS.coral} />
        <rect x="7" y="15" width="6" height="6" rx="1.6" fill={COLORS.sky} />
        <rect x="15" y="15" width="6" height="6" rx="1.6" fill="#FFFFFF" />
        <rect x="23" y="15" width="6" height="6" rx="1.6" fill={COLORS.coral} />
        <rect x="7" y="23" width="6" height="6" rx="1.6" fill={COLORS.sky} opacity=".55" />
        <rect x="15" y="23" width="6" height="6" rx="1.6" fill={COLORS.sky} />
        <rect x="23" y="23" width="6" height="6" rx="1.6" fill={COLORS.coral} />
      </svg>
      <div>
        <div className="brand-name">
          PixelRestore <span>AI</span>
        </div>
        <div className="brand-tagline">Intelligent Image Reconstruction Studio</div>
      </div>
    </div>
  );
}

function Navigation({ active, onNavigate }) {
  return (
    <header className="top-navigation">
      <BrandMark />
      <nav className="nav-tabs" aria-label="Main navigation">
        {NAV_ITEMS.map((item) => (
          <button
            aria-current={active === item ? "page" : undefined}
            className={`nav-tab ${active === item ? "active" : ""}`}
            key={item}
            onClick={() => onNavigate(item)}
            type="button"
          >
            {item}
          </button>
        ))}
      </nav>
    </header>
  );
}

function SectionBanner({ title, subtitle }) {
  return (
    <div className="section-banner">
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
  );
}

function KpiCards({ items }) {
  return (
    <div className={`kpi-grid ${items.length === 3 ? "three" : ""}`}>
      {items.map((item) => {
        const pct = Math.max(4, Math.min(100, Number(item.pct) || 4));
        return (
          <article className={`kpi-card ${item.sky ? "sky" : ""}`} key={item.label}>
            <div className="kpi-top">
              <span className="kpi-label">{item.label}</span>
              <span className="kpi-pill">{item.pill}</span>
            </div>
            <div className="kpi-value">{item.value}</div>
            <div
              aria-hidden="true"
              className="gauge-track"
              role="presentation"
            >
              <span style={{ width: `${pct}%` }} />
            </div>
            <div className="kpi-subtitle">{item.sub}</div>
          </article>
        );
      })}
    </div>
  );
}

function ImageStage({
  step,
  title,
  badge,
  image,
  left,
  right,
  featured = false,
}) {
  return (
    <article className={`image-stage ${featured ? "featured" : ""}`}>
      <div className="stage-head">
        <div className="stage-title-wrap">
          <span className={`step-number ${featured ? "coral" : ""}`}>{step}</span>
          <span className="stage-title">{title}</span>
        </div>
        <span className={`stage-badge ${featured ? "coral" : ""}`}>{badge}</span>
      </div>
      <div className="stage-frame">
        {image ? (
          <img alt={title} className="stage-image" src={image} />
        ) : (
          <div className="image-placeholder">Restoration preview loading…</div>
        )}
      </div>
      <div className="stage-footer">
        <span>{left}</span>
        <span className="muted">{right}</span>
      </div>
    </article>
  );
}

function DataTable({ columns, rows, className = "" }) {
  if (!rows?.length) return <p className="empty-note">No saved rows are available.</p>;
  return (
    <div className={`table-scroll ${className}`}>
      <table>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.key}>{column.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={row.id ?? row.digit ?? row.epoch ?? rowIndex}>
              {columns.map((column) => {
                const value = row[column.key];
                const rendered =
                  column.format?.(value, row) ??
                  (typeof value === "number" ? number(value, 5) : String(value ?? "—"));
                return <td key={column.key}>{rendered}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ChartPanel({ title, children, className = "" }) {
  return (
    <section className={`chart-panel ${className}`}>
      <h3>{title}</h3>
      <div className="chart-area">{children}</div>
    </section>
  );
}

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      <strong>{label}</strong>
      {payload.map((entry) => (
        <div key={entry.dataKey} style={{ color: entry.color }}>
          {entry.name}: {number(entry.value, 5)}
        </div>
      ))}
    </div>
  );
}

function useReconstruction(index, sigma, digitFilter = null) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    if (!Number.isInteger(index) || index < 0 || index > 9999) return undefined;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError("");
      try {
        const next = await restoreImage(index, sigma, digitFilter, controller.signal);
        if (active) setResult(next);
      } catch (requestError) {
        if (active && requestError?.name !== "AbortError") {
          setError(requestError.message);
        }
      } finally {
        if (active) setLoading(false);
      }
    }, 140);
    return () => {
      active = false;
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [index, sigma, digitFilter]);

  return { result, loading, error };
}

function studioKpis(evaluation) {
  const { noisy_baseline: baseline, reconstructed, improvement } = evaluation;
  return [
    {
      label: "Noise Error Reduction",
      pill: "MSE ↓",
      value: `${improvement.mse_reduction_pct.toFixed(1)}%`,
      pct: improvement.mse_reduction_pct,
      sub: `${number(baseline.mse)} → ${number(reconstructed.mse, 5)} MSE`,
    },
    {
      label: "Average Test PSNR",
      pill: `+${improvement.psnr_gain_db.toFixed(2)} dB`,
      value: `${reconstructed.psnr.toFixed(2)} dB`,
      pct: (reconstructed.psnr / 28) * 100,
      sub: `Baseline noisy input: ${baseline.psnr.toFixed(2)} dB`,
    },
    {
      label: "Structural Similarity",
      pill: `+${improvement.ssim_gain.toFixed(4)}`,
      value: reconstructed.ssim.toFixed(4),
      pct: reconstructed.ssim * 100,
      sub: `Baseline noisy SSIM: ${baseline.ssim.toFixed(4)}`,
    },
    {
      label: "Unseen Benchmark",
      pill: "100% Held-Out",
      value: evaluation.num_test_images.toLocaleString(),
      pct: 100,
      sub: "Verified test-set images evaluated",
      sky: true,
    },
  ];
}

function StudioPage({ data, onNavigate }) {
  const [digit, setDigit] = useState(8);
  const index = data.test_labels.findIndex((label) => label === digit);
  const { result, loading, error } = useReconstruction(index, 0.4);
  return (
    <>
      <section className="hero-shell">
        <div className="eyebrow">Neural Denoising Engine · Real-Time Inference</div>
        <h1 className="hero-title">
          Precision Image Reconstruction,{" "}
          <span>Engineered for Clarity.</span>
        </h1>
        <p className="hero-description">
          PixelRestore AI eliminates heavy Gaussian sensor corruption while preserving crisp
          stroke geometry, structural contrast, and clean tonal boundaries across unseen
          grayscale imagery.
        </p>
      </section>
      <div className="showcase-toolbar">
        <button className="button primary launch-button" onClick={() => onNavigate("Reconstruction")}>
          Launch Reconstruction Studio →
        </button>
        <label className="visually-hidden" htmlFor="showcase-digit">Showcase Specimen</label>
        <select
          aria-label="Showcase Specimen"
          className="control-select"
          id="showcase-digit"
          onChange={(event) => setDigit(Number(event.target.value))}
          value={digit}
        >
          {[8, 3, 2, 0, 7, 5, 6, 9, 4, 1].map((value) => (
            <option key={value} value={value}>Showcase Digit {value} (σ = 0.40)</option>
          ))}
        </select>
        <p>Live inference on held-out test specimens — switch digits or open the full workspace to vary noise.</p>
      </div>
      <ErrorNotice message={error} />
      <div className="stage-grid">
        <ImageStage
          step="01"
          title="Original"
          badge={`28×28 · Test #${index}`}
          image={result?.original}
          left="Ground-Truth Reference"
          right="SSIM 1.000"
        />
        <ImageStage
          step="02"
          title="Noisy input"
          badge="Gaussian σ = 0.40"
          image={result?.noisy}
          left={`PSNR ${formatMetric(result?.noisy_metrics?.psnr, 2)} dB`}
          right={`SSIM ${formatMetric(result?.noisy_metrics?.ssim, 3)}`}
        />
        <ImageStage
          step="03"
          title="AI reconstructed"
          badge={result ? `${metricDifference(result.reconstructed_metrics.psnr, result.noisy_metrics.psnr, 2)} dB Restored` : "Restoring…"}
          image={result?.reconstructed}
          left={`PSNR ${formatMetric(result?.reconstructed_metrics?.psnr, 2)} dB`}
          right={`SSIM ${formatMetric(result?.reconstructed_metrics?.ssim, 3)}`}
          featured
        />
      </div>
      {loading && <p className="loading-caption">Updating live reconstruction…</p>}
      <KpiCards items={studioKpis(data.evaluation)} />
    </>
  );
}

function ReconstructionPage({ labels }) {
  const [digitFilter, setDigitFilter] = useState("All");
  const [index, setIndex] = useState(0);
  const [sigma, setSigma] = useState(0.4);
  const [showResidual, setShowResidual] = useState(false);
  const filterValue = digitFilter === "All" ? null : Number(digitFilter);
  const { result, loading, error } = useReconstruction(index, sigma, filterValue);

  function changeDigitFilter(value) {
    setDigitFilter(value);
    if (value !== "All") {
      setIndex((current) => resolveFilteredIndex(current, labels, Number(value)));
    }
  }

  function chooseRandom() {
    const candidates = digitFilter === "All"
      ? labels.map((_, sampleIndex) => sampleIndex)
      : labels.flatMap((label, sampleIndex) => label === Number(digitFilter) ? [sampleIndex] : []);
    if (candidates.length) {
      setIndex(candidates[Math.floor(Math.random() * candidates.length)]);
    }
  }

  function changeIndex(value) {
    const requested = Math.max(0, Math.min(9999, Number(value) || 0));
    setIndex(resolveFilteredIndex(requested, labels, filterValue));
  }

  const noisy = result?.noisy_metrics;
  const restored = result?.reconstructed_metrics;
  const reduction = noisy?.mse > 0
    ? 100 * (noisy.mse - restored.mse) / noisy.mse
    : 0;
  return (
    <>
      <SectionBanner
        title="Reconstruction Workspace"
        subtitle="Inspect synchronized original, corrupted, and AI-reconstructed images with real-time MSE, PSNR, and SSIM telemetry."
      />
      <div className="control-toolbar reconstruction-controls">
        <label className="field-control">
          <span>Digit Class Filter</span>
          <select className="control-select" onChange={(event) => changeDigitFilter(event.target.value)} value={digitFilter}>
            <option value="All">All Digits (0–9)</option>
            {Array.from({ length: 10 }, (_, value) => (
              <option key={value} value={value}>Digit {value}</option>
            ))}
          </select>
        </label>
        <label className="field-control image-index-control">
          <span>Image Index (test set 0–9999)</span>
          <input
            className="control-input"
            max="9999"
            min="0"
            onChange={(event) => changeIndex(event.target.value)}
            type="number"
            value={index}
          />
        </label>
        <label className="field-control sigma-control">
          <span>Gaussian Noise Intensity (σ) <b>{sigma.toFixed(2)}</b></span>
          <input max="1" min="0" onChange={(event) => setSigma(Number(event.target.value))} step="0.05" type="range" value={sigma} />
        </label>
        <button className="button primary random-button" onClick={chooseRandom} type="button">Random Sample</button>
        <label className="toggle-control">
          <input checked={showResidual} onChange={(event) => setShowResidual(event.target.checked)} type="checkbox" />
          <span>Residual Map</span>
        </label>
      </div>
      <ErrorNotice message={error} />
      <div className="stage-grid">
        <ImageStage
          step="01"
          title="Original"
          badge={result ? `Digit ${result.digit} · #${result.index}` : "Held-Out Test Image"}
          image={result?.original}
          left="MSE 0.00000"
          right="SSIM 1.0000"
        />
        <ImageStage
          step="02"
          title="Noisy input"
          badge={`σ = ${sigma.toFixed(2)}`}
          image={result?.noisy}
          left={`MSE ${formatMetric(noisy?.mse, 5)}`}
          right={`PSNR ${formatMetric(noisy?.psnr, 2)} dB`}
        />
        <ImageStage
          step="03"
          title="AI reconstructed"
          badge={`SSIM ${formatMetric(restored?.ssim, 4)}`}
          image={result?.reconstructed}
          left={`MSE ${formatMetric(restored?.mse, 5)}`}
          right={`PSNR ${formatMetric(restored?.psnr, 2)} dB`}
          featured
        />
      </div>
      {loading && <p className="loading-caption">Calculating reconstruction and fidelity metrics…</p>}
      <KpiCards
        items={[
          {
            label: "Mean Squared Error (MSE)",
            pill: noisy && restored ? metricDifference(restored.mse, noisy.mse, 5) : "—",
            value: formatMetric(restored?.mse, 6),
            pct: Math.max(5, Math.min(100, reduction)),
            sub: `Noisy input MSE: ${formatMetric(noisy?.mse, 6)}`,
          },
          {
            label: "Peak Signal-to-Noise Ratio",
            pill: noisy && restored ? `${metricDifference(restored.psnr, noisy.psnr, 2)} dB` : "—",
            value: `${formatMetric(restored?.psnr, 2)} dB`,
            pct: (Number(restored?.psnr) / 30) * 100,
            sub: `Noisy input PSNR: ${formatMetric(noisy?.psnr, 2)} dB`,
          },
          {
            label: "Structural Similarity (SSIM)",
            pill: noisy && restored ? metricDifference(restored.ssim, noisy.ssim, 4) : "—",
            value: formatMetric(restored?.ssim, 4),
            pct: Number(restored?.ssim) * 100,
            sub: `Noisy input SSIM: ${formatMetric(noisy?.ssim, 4)}`,
          },
        ]}
      />
      {showResidual && result && (
        <div className="residual-layout">
          <ImageStage
            step="Δ"
            title="Pixel Residual |Original − Reconstructed|"
            badge="Absolute difference"
            image={result.residual}
            left="Mean absolute pixel error"
            right="Sky → Coral Scale"
          />
          <section className="surface-card residual-table">
            <h3>Specimen Fidelity Table</h3>
            <DataTable
              columns={[
                { key: "stage", label: "Stage" },
                { key: "mse", label: "MSE (↓)", format: (value) => formatMetric(value, 6) },
                { key: "psnr", label: "PSNR dB (↑)", format: (value) => formatMetric(value, 2) },
                { key: "ssim", label: "SSIM (↑)", format: (value) => formatMetric(value, 4) },
              ]}
              rows={[
                { stage: "Noisy input", ...noisy },
                { stage: "AI reconstructed", ...restored },
              ]}
            />
          </section>
        </div>
      )}
    </>
  );
}

function LossChart({ rows, valueKey, validationKey, yLabel }) {
  return (
    <ResponsiveContainer height="100%" width="100%">
      <LineChart data={rows} margin={{ top: 14, right: 16, bottom: 8, left: 16 }}>
        <CartesianGrid stroke="#ECEFF4" strokeDasharray="4 4" />
        <XAxis dataKey="epoch" label={{ value: "Epoch", position: "insideBottom", offset: -2 }} tick={{ fill: COLORS.body, fontSize: 11 }} />
        <YAxis
          label={{
            value: yLabel,
            angle: -90,
            position: "insideLeft",
            style: { textAnchor: "middle", fontSize: 11, fill: COLORS.body },
            dx: -4,
          }}
          tick={{ fill: COLORS.body, fontSize: 11 }}
        />
        <Tooltip content={<ChartTooltip />} />
        <Legend />
        <Line dataKey={valueKey} name="Training" stroke={COLORS.navy} strokeWidth={2.8} dot={{ r: 3 }} />
        <Line dataKey={validationKey} name="Validation" stroke={COLORS.coral} strokeWidth={2.8} dot={{ r: 3 }} />
      </LineChart>
    </ResponsiveContainer>
  );
}

function ArchitectureFlow() {
  const nodes = [
    "Input 28×28×1",
    "Conv2D(32) + BN + LeakyReLU + Pool 14×14×32",
    "Conv2D(64) + BN + LeakyReLU + Pool 7×7×64",
    "Conv2D(64) + BN + LeakyReLU 7×7×64",
    "ConvTranspose(64) + BN + LeakyReLU 14×14×64",
    "ConvTranspose(32) + BN + LeakyReLU 28×28×32",
    "Conv2D(32) + BN + LeakyReLU 28×28×32",
    "Conv2D(1, Sigmoid) 28×28×1",
  ];
  return (
    <div className="architecture-flow">
      {nodes.map((node, index) => (
        <span className={`architecture-node ${index === 3 ? "latent" : ""} ${index === 7 ? "output" : ""}`} key={node}>
          {index > 0 && <span className="flow-arrow" aria-hidden="true">→</span>}
          {node}
        </span>
      ))}
    </div>
  );
}

function TrainingForm({ trainingEnabled = true, trainingNotice = "", onModelUpdated }) {
  const [settings, setSettings] = useState({
    epochs: 8,
    batch_size: 128,
    learning_rate: 0.001,
    noise_factor: 0.4,
    train_samples: 27000,
    overwrite_default: false,
  });
  const [jobId, setJobId] = useState("");
  const [job, setJob] = useState(null);
  const [error, setError] = useState("");
  const isRunning = Boolean(job && ["queued", "running"].includes(job.status));

  useEffect(() => {
    if (!jobId || !job || !["queued", "running"].includes(job.status)) return undefined;
    let active = true;
    const poll = async () => {
      try {
        const current = await getTrainingStatus(jobId);
        if (!active) return;
        if (current.status === "completed" && settings.overwrite_default) {
          const model = await getModelStatus();
          if (active) onModelUpdated(model);
        }
        if (active) setJob(current);
      } catch (pollError) {
        if (active) {
          setJobId("");
          setJob(null);
          setError(pollError.message || "Training status could not be retrieved.");
        }
      }
    };
    poll();
    const timer = window.setInterval(poll, 1200);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [jobId, job?.status, settings.overwrite_default, onModelUpdated]);

  async function submitTraining(event) {
    event.preventDefault();
    if (!trainingEnabled || isRunning) return;
    setError("");
    setJobId("");
    setJob(null);
    try {
      const started = await startTraining(settings);
      if (!started?.job_id) {
        throw new Error("The server did not return a valid training job ID.");
      }
      setJobId(started.job_id);
      setJob({ status: started.status, progress: 0, epoch: 0, total_epochs: settings.epochs });
    } catch (requestError) {
      setJobId("");
      setJob(null);
      setError(requestError.message);
    }
  }

  const progressRows = job?.progress_history ?? [];
  return (
    <>
      <div className="section-divider" />
      <h2 className="subsection-title">Train Custom Model Checkpoint</h2>
      {!trainingEnabled && (
        <div className="info-notice" role="status">
          <strong>Interactive training is unavailable on this deployment.</strong>
          <span>
            {trainingNotice ||
              "The pre-trained CDAE model and saved evaluation results remain active for all reconstructions and benchmarks. Run custom training locally with `python -m src.train`."}
          </span>
        </div>
      )}
      <form className="training-form" onSubmit={submitTraining}>
        <label className="field-control">
          <span>Epochs</span>
          <input disabled={!trainingEnabled || isRunning} max="50" min="1" onChange={(event) => setSettings({ ...settings, epochs: Number(event.target.value) })} type="number" value={settings.epochs} />
        </label>
        <label className="field-control">
          <span>Batch Size</span>
          <select disabled={!trainingEnabled || isRunning} onChange={(event) => setSettings({ ...settings, batch_size: Number(event.target.value) })} value={settings.batch_size}>
            {[64, 128, 256].map((value) => <option key={value}>{value}</option>)}
          </select>
        </label>
        <label className="field-control">
          <span>Learning Rate</span>
          <select disabled={!trainingEnabled || isRunning} onChange={(event) => setSettings({ ...settings, learning_rate: Number(event.target.value) })} value={settings.learning_rate}>
            {[[0.0001, "0.0001"], [0.0005, "0.0005"], [0.001, "0.001"], [0.002, "0.002"]].map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <label className="field-control">
          <span>Training Noise (σ): {settings.noise_factor.toFixed(2)}</span>
          <input disabled={!trainingEnabled || isRunning} max="0.8" min="0.1" onChange={(event) => setSettings({ ...settings, noise_factor: Number(event.target.value) })} step="0.05" type="range" value={settings.noise_factor} />
        </label>
        <label className="field-control">
          <span>Training Samples</span>
          <select disabled={!trainingEnabled || isRunning} onChange={(event) => setSettings({ ...settings, train_samples: Number(event.target.value) })} value={settings.train_samples}>
            {[54000, 27000, 10000].map((value) => <option key={value} value={value}>{value.toLocaleString()}</option>)}
          </select>
        </label>
        <label className="checkbox-field">
          <input checked={settings.overwrite_default} disabled={!trainingEnabled || isRunning} onChange={(event) => setSettings({ ...settings, overwrite_default: event.target.checked })} type="checkbox" />
          <span>Update primary active model checkpoint</span>
        </label>
        <button className="button primary train-button" disabled={!trainingEnabled || isRunning} type="submit">
          {!trainingEnabled
            ? "Training Unavailable on Deployment"
            : isRunning
              ? "Training in progress…"
              : "Start Model Training"}
        </button>
      </form>
      <ErrorNotice message={error || (job?.status === "failed" ? job.error : "")} />
      {job && (
        <div className="training-progress surface-card">
          <div className="progress-caption">
            <strong>{job.status === "completed" ? "Training complete" : `Training ${job.status}`}</strong>
            <span>{job.epoch ?? 0}/{job.total_epochs ?? settings.epochs} epochs</span>
          </div>
          <progress max="1" value={job.progress ?? 0} />
          {job.result && (
            <p>
              Completed in {Number(job.result.training_time_seconds).toFixed(1)}s · Best Validation MSE:{" "}
              {Number(job.result.best_val_loss).toFixed(6)}
            </p>
          )}
          {progressRows.length > 0 && (
            <div className="small-chart">
              <ResponsiveContainer height="100%" width="100%">
                <LineChart data={progressRows}>
                  <CartesianGrid stroke="#ECEFF4" strokeDasharray="4 4" />
                  <XAxis dataKey="epoch" />
                  <YAxis />
                  <Tooltip content={<ChartTooltip />} />
                  <Legend />
                  <Line dataKey="training" name="Train MSE" stroke={COLORS.navy} />
                  <Line dataKey="validation" name="Validation MSE" stroke={COLORS.coral} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      )}
    </>
  );
}

function ModelLabPage({ model, trainingEnabled, trainingNotice, onModelUpdated }) {
  const history = model.training;
  const trainHistory = history.history;
  const epochs = trainHistory.loss.map((value, index) => ({
    epoch: index + 1,
    train_mse: value,
    val_mse: trainHistory.val_loss[index],
    train_mae: trainHistory.mae[index],
    val_mae: trainHistory.val_mae[index],
  }));
  return (
    <>
      <SectionBanner
        title="Model Lab"
        subtitle={
          trainingEnabled
            ? "Convolutional denoising autoencoder architecture, training configuration, recorded loss trajectories, and interactive training."
            : "Convolutional denoising autoencoder architecture, training configuration, and recorded loss trajectories."
        }
      />
      <KpiCards
        items={[
          { label: "Engine Checkpoint", pill: `${(model.checkpoint_size_mb ?? 1.48).toFixed(2)} MB`, value: model.loaded ? "Verified" : "Untrained", pct: model.loaded ? 100 : 15, sub: "models/denoising_autoencoder.keras", sky: true },
          { label: "Network Parameters", pill: `${model.layer_count} Layers`, value: model.parameters.toLocaleString(), pct: 88, sub: "28×28×1 → 7×7×64 → 28×28×1", sky: true },
          { label: "Training Configuration", pill: `Batch ${history.batch_size}`, value: `${history.epochs_completed} Epochs`, pct: 100, sub: `Adam lr=${history.learning_rate} · σ_train=${history.noise_factor.toFixed(2)}` },
          { label: "Best Validation MSE", pill: "Converged", value: history.best_val_loss.toFixed(6), pct: 94, sub: `Final Train MSE: ${history.final_train_loss.toFixed(6)}` },
        ]}
      />
      <ArchitectureFlow />
      <div className="chart-grid two">
        <ChartPanel title="MSE Reconstruction Loss Across Epochs">
          <LossChart rows={epochs} valueKey="train_mse" validationKey="val_mse" yLabel="Mean Squared Error (MSE)" />
        </ChartPanel>
        <ChartPanel title="Mean Absolute Error (MAE) Across Epochs">
          <LossChart rows={epochs} valueKey="train_mae" validationKey="val_mae" yLabel="Mean Absolute Error (MAE)" />
        </ChartPanel>
      </div>
      <details className="expandable surface-card">
        <summary>Inspect Network Layer Architecture &amp; Epoch History Tables</summary>
        <div className="table-section">
          <h3>Network Architecture Layers</h3>
          <DataTable
            columns={[
              { key: "Layer Name", label: "Layer Name" },
              { key: "Stage", label: "Stage" },
              { key: "Layer Type", label: "Layer Type" },
              { key: "Output Shape", label: "Output Shape" },
              { key: "Parameters", label: "Parameters", format: (value) => Number(value).toLocaleString() },
            ]}
            rows={model.architecture}
          />
          <h3>Epoch-by-Epoch Loss Log</h3>
          <DataTable
            columns={[
              { key: "epoch", label: "Epoch", format: (value) => String(value) },
              { key: "train_mse", label: "Train MSE" },
              { key: "val_mse", label: "Validation MSE" },
              { key: "train_mae", label: "Train MAE" },
              { key: "val_mae", label: "Validation MAE" },
            ]}
            rows={epochs}
          />
        </div>
      </details>
      {trainingEnabled && (
        <TrainingForm
          onModelUpdated={onModelUpdated}
          trainingEnabled={trainingEnabled}
          trainingNotice={trainingNotice}
        />
      )}
    </>
  );
}

function BarMetricChart({ title, rows, valueKeys, labels }) {
  return (
    <ChartPanel title={title}>
      <ResponsiveContainer height="100%" width="100%">
        <BarChart data={rows} margin={{ top: 12, right: 12, bottom: 10, left: 4 }}>
          <CartesianGrid stroke="#ECEFF4" strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey="digit" tick={{ fill: COLORS.body }} />
          <YAxis tick={{ fill: COLORS.body, fontSize: 11 }} />
          <Tooltip content={<ChartTooltip />} />
          <Legend />
          {valueKeys.map((key, index) => (
            <Bar
              dataKey={key}
              fill={index === 0 ? COLORS.sky : COLORS.coral}
              key={key}
              name={labels[index]}
              radius={[4, 4, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </ChartPanel>
  );
}

function HistogramChart({ metric, title, distributions }) {
  const rows = useMemo(() => {
    if (distributions?.histograms?.[metric]) {
      return distributions.histograms[metric];
    }
    return buildHistogram(
      distributions?.values?.filter((item) => item.metric === metric) ?? [],
      36,
    );
  }, [distributions, metric]);
  return (
    <ChartPanel title={title}>
      <ResponsiveContainer height="100%" width="100%">
        <BarChart data={rows} margin={{ top: 10, right: 8, bottom: 14, left: 0 }}>
          <CartesianGrid stroke="#ECEFF4" strokeDasharray="4 4" vertical={false} />
          <XAxis dataKey="range" tickFormatter={(value) => number(value, 2)} tick={{ fontSize: 10 }} />
          <YAxis allowDecimals={false} tick={{ fontSize: 10 }} />
          <Tooltip content={<ChartTooltip />} />
          <Legend />
          <Bar dataKey="Noisy input" fill={COLORS.sky} fillOpacity={0.75} name="Noisy input" />
          <Bar dataKey="AI reconstructed" fill={COLORS.coral} fillOpacity={0.8} name="Reconstructed" />
        </BarChart>
      </ResponsiveContainer>
    </ChartPanel>
  );
}

function ComparisonGrid({ items, title }) {
  if (!items?.length) return null;
  const columns = items.length;
  return (
    <section className="comparison-showcase">
      <h3>{title}</h3>
      <div className="comparison-scroll">
        <div className="comparison-grid" style={{ "--sample-columns": columns }}>
          <div className="comparison-label empty" />
          {items.map((item, index) => (
            <div className="comparison-heading" key={`${item.sigma}-${index}`}>
              {item.title ?? `σ = ${Number(item.sigma).toFixed(2)}`}
            </div>
          ))}
          <div className="comparison-label">Original</div>
          {items.map((item, index) => <img alt={`Original ${index + 1}`} key={`c${index}`} src={item.original} />)}
          <div className="comparison-label">Noisy input</div>
          {items.map((item, index) => <img alt={`Noisy input ${index + 1}`} key={`n${index}`} src={item.noisy} />)}
          <div className="comparison-label">AI reconstructed</div>
          {items.map((item, index) => <img alt={`AI reconstructed ${index + 1}`} key={`r${index}`} src={item.reconstructed} />)}
          <div className="comparison-label empty" />
          {items.map((item, index) => (
            <div className="comparison-metric" key={`m${index}`}>
              {formatMetric(item.reconstructed_metrics?.psnr, 2)} · {formatMetric(item.reconstructed_metrics?.ssim, 3)}
            </div>
          ))}
        </div>
      </div>
      {items.length > 1 && (
        <p className="comparison-legend">Reconstructed labels show PSNR (dB) · SSIM</p>
      )}
    </section>
  );
}

function PerformancePage({ data }) {
  const evaluation = data.evaluation;
  const [distributions, setDistributions] = useState(null);
  const [distributionError, setDistributionError] = useState("");
  const [mode, setMode] = useState("Digits 0–9 Showcase");
  const [sigma, setSigma] = useState(0.4);
  const [samples, setSamples] = useState([]);
  const [sampleError, setSampleError] = useState("");
  const [sampleLoading, setSampleLoading] = useState(false);

  useEffect(() => {
    let active = true;
    getDistributions()
      .then((result) => { if (active) setDistributions(result); })
      .catch((error) => { if (active) setDistributionError(error.message); });
    return () => { active = false; };
  }, []);

  const indices = useMemo(() => {
    if (mode === "Sequential Test Batch") return Array.from({ length: 10 }, (_, index) => index);
    return Array.from({ length: 10 }, (_, digit) => data.test_labels.findIndex((label) => label === digit));
  }, [data.test_labels, mode]);

  useEffect(() => {
    let active = true;
    setSampleLoading(true);
    restoreBatch(indices, sigma)
      .then((result) => { if (active) setSamples(result.results); })
      .catch((error) => { if (active) setSampleError(error.message); })
      .finally(() => { if (active) setSampleLoading(false); });
    return () => { active = false; };
  }, [indices, sigma]);

  const { noisy_baseline: baseline, reconstructed, improvement } = evaluation;
  const summaryRows = [
    { stage: "Noisy input", ...baseline },
    { stage: "AI reconstructed", ...reconstructed },
  ];
  return (
    <>
      <SectionBanner
        title="Performance"
        subtitle="Verified reconstruction metrics, per-digit class fidelity, and distributional behavior across 10,000 unseen test images."
      />
      <KpiCards
        items={[
          { label: "Unseen Test MSE", pill: `−${improvement.mse_reduction_pct.toFixed(2)}%`, value: reconstructed.mse.toFixed(6), pct: improvement.mse_reduction_pct, sub: `Noisy baseline: ${baseline.mse.toFixed(6)}` },
          { label: "Unseen Test PSNR", pill: `+${improvement.psnr_gain_db.toFixed(2)} dB`, value: `${reconstructed.psnr.toFixed(2)} dB`, pct: (reconstructed.psnr / 28) * 100, sub: `Noisy baseline: ${baseline.psnr.toFixed(2)} dB` },
          { label: "Unseen Test SSIM", pill: `+${improvement.ssim_gain.toFixed(4)}`, value: reconstructed.ssim.toFixed(4), pct: reconstructed.ssim * 100, sub: `Noisy baseline: ${baseline.ssim.toFixed(4)}` },
          { label: "Test Partition", pill: `σ = ${evaluation.noise_factor.toFixed(2)}`, value: evaluation.num_test_images.toLocaleString(), pct: 100, sub: "Zero overlap with training/validation", sky: true },
        ]}
      />
      <DataTable
        columns={[
          { key: "stage", label: "Evaluation Stage" },
          { key: "mse", label: "MSE (Mean ± Std)", format: (value, row) => `${number(value, 6)} ± ${number(row.mse_std, 6)}` },
          { key: "psnr", label: "PSNR (Mean ± Std)", format: (value, row) => `${number(value, 2)} ± ${number(row.psnr_std, 2)} dB` },
          { key: "ssim", label: "SSIM (Mean ± Std)", format: (value, row) => `${number(value, 4)} ± ${number(row.ssim_std, 4)}` },
        ]}
        rows={summaryRows}
      />
      <div className="chart-grid two spaced">
        <BarMetricChart
          labels={["Noisy Input", "Reconstructed"]}
          rows={evaluation.per_digit}
          title="Mean PSNR (dB) by Digit Class"
          valueKeys={["noisy_psnr", "reconstructed_psnr"]}
        />
        <BarMetricChart
          labels={["Noisy Input", "Reconstructed"]}
          rows={evaluation.per_digit}
          title="Mean SSIM by Digit Class"
          valueKeys={["noisy_ssim", "reconstructed_ssim"]}
        />
      </div>
      <details className="expandable surface-card">
        <summary>View Per-Digit Numerical Table</summary>
        <DataTable
          columns={[
            { key: "digit", label: "Digit", format: (value) => String(value) },
            { key: "count", label: "Count", format: (value) => Number(value).toLocaleString() },
            { key: "noisy_mse", label: "Noisy MSE" },
            { key: "reconstructed_mse", label: "Reconstructed MSE" },
            { key: "noisy_psnr", label: "Noisy PSNR" },
            { key: "reconstructed_psnr", label: "Reconstructed PSNR" },
            { key: "noisy_ssim", label: "Noisy SSIM" },
            { key: "reconstructed_ssim", label: "Reconstructed SSIM" },
          ]}
          rows={evaluation.per_digit}
        />
      </details>
      <h2 className="subsection-title">Test-Set Metric Distributions</h2>
      <p className="muted-copy">
        Distributions use the first {distributions?.sample_count?.toLocaleString() ?? "2,000"} of 10,000 held-out test images; the aggregate benchmark above uses all recorded evaluation images.
      </p>
      <ErrorNotice message={distributionError} />
      <div className="chart-grid three">
        <HistogramChart metric="mse" title="MSE Distribution (↓)" distributions={distributions} />
        <HistogramChart metric="psnr" title="PSNR Distribution (↑)" distributions={distributions} />
        <HistogramChart metric="ssim" title="SSIM Distribution (↑)" distributions={distributions} />
      </div>
      <h2 className="subsection-title">Multi-Sample Reconstruction Showcase</h2>
      <div className="showcase-toolbar compact">
        <label className="field-control">
          <span>Sample Selection</span>
          <select className="control-select" onChange={(event) => setMode(event.target.value)} value={mode}>
            <option>Digits 0–9 Showcase</option>
            <option>Sequential Test Batch</option>
          </select>
        </label>
        <label className="field-control sigma-control">
          <span>Batch Noise Intensity (σ): {sigma.toFixed(2)}</span>
          <input max="0.9" min="0.1" onChange={(event) => setSigma(Number(event.target.value))} step="0.05" type="range" value={sigma} />
        </label>
      </div>
      <ErrorNotice message={sampleError} />
      {sampleLoading && <p className="loading-caption">Restoring showcase images…</p>}
      <ComparisonGrid
        items={samples.map((sample) => ({
          ...sample,
          title: `Digit ${sample.digit}`,
        }))}
        title="Original, noisy input, and AI-reconstructed samples"
      />
    </>
  );
}

function MultiLineChart({ rows, xKey, series, yLabel }) {
  return (
    <ResponsiveContainer height="100%" width="100%">
      <LineChart data={rows} margin={{ top: 12, right: 18, bottom: 12, left: 8 }}>
        <CartesianGrid stroke="#ECEFF4" strokeDasharray="4 4" />
        <XAxis dataKey={xKey} tick={{ fill: COLORS.body, fontSize: 11 }} />
        <YAxis label={{ value: yLabel, angle: -90, position: "insideLeft" }} tick={{ fill: COLORS.body, fontSize: 11 }} />
        <Tooltip content={<ChartTooltip />} />
        <Legend />
        {series.map((line) => (
          <Line
            dataKey={line.key}
            dot={{ r: 3 }}
            key={line.key}
            name={line.name}
            stroke={line.color}
            strokeDasharray={line.dash}
            strokeWidth={2.5}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function ExperimentsPage({ experiments }) {
  const [digit, setDigit] = useState(3);
  const [progression, setProgression] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setError("");
    getProgression(digit)
      .then((result) => { if (active) setProgression(result); })
      .catch((requestError) => { if (active) setError(requestError.message); });
    return () => { active = false; };
  }, [digit]);

  const sweepSeries = [
    { key: "noisy_mse", name: "Noisy Input", color: COLORS.chartSlate, dash: "5 4" },
    { key: "reconstructed_mse", name: "Reconstructed Output", color: COLORS.coral },
  ];
  const psnrSeries = [
    { key: "noisy_psnr", name: "Noisy Input", color: COLORS.chartSlate, dash: "5 4" },
    { key: "reconstructed_psnr", name: "Reconstructed Output", color: COLORS.coral },
  ];
  const ssimSeries = [
    { key: "noisy_ssim", name: "Noisy Input", color: COLORS.chartSlate, dash: "5 4" },
    { key: "reconstructed_ssim", name: "Reconstructed Output", color: COLORS.coral },
  ];
  const regimeTestLevels = [...new Set(
    experiments.regime_results.map((row) => row.test_noise_factor),
  )].sort((a, b) => a - b);
  const regimeRows = regimeTestLevels.map((sigma) => {
    const rows = experiments.regime_results.filter((row) => row.test_noise_factor === sigma);
    const result = { test_noise_factor: sigma };
    rows.forEach((row) => {
      result[`Model σ_train = ${Number(row.train_noise_factor).toFixed(2)}`] = row.reconstructed_psnr;
      result[`SSIM σ_train = ${Number(row.train_noise_factor).toFixed(2)}`] = row.reconstructed_ssim;
      result.noisy_psnr = row.noisy_psnr;
      result.noisy_ssim = row.noisy_ssim;
    });
    return result;
  });
  const regimePsnrSeries = [
    { key: "Model σ_train = 0.20", name: "Model σ_train = 0.20", color: COLORS.skyDark },
    { key: "Model σ_train = 0.40", name: "Model σ_train = 0.40", color: COLORS.coral },
    { key: "Model σ_train = 0.60", name: "Model σ_train = 0.60", color: COLORS.navy },
    { key: "noisy_psnr", name: "Noisy Input (No Denoising)", color: "#EF4444", dash: "2 4" },
  ];
  const regimeSsimSeries = [
    { key: "SSIM σ_train = 0.20", name: "Model σ_train = 0.20", color: COLORS.skyDark },
    { key: "SSIM σ_train = 0.40", name: "Model σ_train = 0.40", color: COLORS.coral },
    { key: "SSIM σ_train = 0.60", name: "Model σ_train = 0.60", color: COLORS.navy },
    { key: "noisy_ssim", name: "Noisy Input (No Denoising)", color: "#EF4444", dash: "2 4" },
  ];
  const progressionRows = progression?.samples.map((sample) => ({
    ...sample,
    title: `σ = ${Number(sample.sigma).toFixed(2)}`,
  }));

  return (
    <>
      <SectionBanner
        title="Experiments"
        subtitle="Controlled evaluation across Gaussian noise intensities (σ = 0.10 to 0.80) and cross-noise training generalization."
      />
      <h2 className="subsection-title">Noise-Intensity Sweep (σ = 0.10 – 0.80)</h2>
      <p className="muted-copy">Each saved sweep point was evaluated on {experiments.num_test_images_sweep.toLocaleString()} held-out test images.</p>
      <div className="chart-grid three">
        <ChartPanel title="MSE vs Noise Intensity (↓)">
          <MultiLineChart rows={experiments.sweep_results} xKey="noise_factor" series={sweepSeries} yLabel="MSE" />
        </ChartPanel>
        <ChartPanel title="PSNR (dB) vs Noise Intensity (↑)">
          <MultiLineChart rows={experiments.sweep_results} xKey="noise_factor" series={psnrSeries} yLabel="PSNR (dB)" />
        </ChartPanel>
        <ChartPanel title="SSIM vs Noise Intensity (↑)">
          <MultiLineChart rows={experiments.sweep_results} xKey="noise_factor" series={ssimSeries} yLabel="SSIM" />
        </ChartPanel>
      </div>
      <label className="field-control digit-progression-control">
        <span>Inspect Digit Progression Across Noise Levels</span>
        <select className="control-select" onChange={(event) => setDigit(Number(event.target.value))} value={digit}>
          {Array.from({ length: 10 }, (_, value) => <option key={value}>{value}</option>)}
        </select>
      </label>
      <ErrorNotice message={error} />
      {progression && (
        <ComparisonGrid
          items={progressionRows}
          title={`Visual Reconstruction Progression — Digit ${progression.digit}`}
        />
      )}
      <DataTable
        columns={[
          { key: "noise_factor", label: "Noise σ" },
          { key: "noisy_mse", label: "Noisy MSE" },
          { key: "reconstructed_mse", label: "Reconstructed MSE" },
          { key: "mse_reduction_pct", label: "MSE Reduction %" },
          { key: "noisy_psnr", label: "Noisy PSNR" },
          { key: "reconstructed_psnr", label: "Reconstructed PSNR" },
          { key: "noisy_ssim", label: "Noisy SSIM" },
          { key: "reconstructed_ssim", label: "Reconstructed SSIM" },
        ]}
        rows={experiments.sweep_results}
      />
      <div className="section-divider" />
      <h2 className="subsection-title">Cross-Noise Generalization (σ_train ∈ {"{0.20, 0.40, 0.60}"})</h2>
      <p className="muted-copy">Each training/test-noise combination was evaluated on {experiments.num_test_images_regime.toLocaleString()} held-out test images.</p>
      <div className="chart-grid two">
        <ChartPanel title="Cross-Regime PSNR (dB)">
          <MultiLineChart rows={regimeRows} xKey="test_noise_factor" series={regimePsnrSeries} yLabel="PSNR (dB)" />
        </ChartPanel>
        <ChartPanel title="Cross-Regime SSIM">
          <MultiLineChart rows={regimeRows} xKey="test_noise_factor" series={regimeSsimSeries} yLabel="SSIM" />
        </ChartPanel>
      </div>
      <details className="expandable surface-card">
        <summary>View Cross-Noise Generalization Data Table</summary>
        <DataTable
          columns={[
            { key: "train_noise_factor", label: "Training σ" },
            { key: "test_noise_factor", label: "Test σ" },
            { key: "noisy_mse", label: "Noisy MSE" },
            { key: "reconstructed_mse", label: "Reconstructed MSE" },
            { key: "noisy_psnr", label: "Noisy PSNR" },
            { key: "reconstructed_psnr", label: "Reconstructed PSNR" },
            { key: "noisy_ssim", label: "Noisy SSIM" },
            { key: "reconstructed_ssim", label: "Reconstructed SSIM" },
          ]}
          rows={experiments.regime_results}
        />
      </details>
    </>
  );
}

function AboutPage({ model, assets }) {
  const [summary, setSummary] = useState(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let active = true;
    getDatasetSummary()
      .then((result) => { if (active) setSummary(result); })
      .catch((requestError) => { if (active) setError(requestError.message); });
    return () => { active = false; };
  }, []);

  const integrityRows = [
    { component: "Dataset Cache", status: assets.dataset_cached ? "Verified" : "Missing" },
    { component: "Partition Split", status: summary ? `${summary.train_samples.toLocaleString()} / ${summary.val_samples.toLocaleString()} / ${summary.test_samples.toLocaleString()}` : "Loading…" },
    { component: "Primary CDAE Engine", status: model.loaded ? "Loaded" : "Missing" },
    { component: "Multi-Noise Checkpoints", status: assets.comparison_models ? "Verified" : "Missing" },
    { component: "10k Unseen Test Benchmark", status: assets.evaluation ? "Verified" : "Missing" },
    { component: "Output Activation", status: "Sigmoid" },
  ];
  return (
    <>
      <SectionBanner
        title="About PixelRestore AI"
        subtitle="Architecture, signal restoration methodology, and system health diagnostics."
      />
      <ErrorNotice message={error} />
      <div className="about-layout">
        <article className="about-copy">
          <h3>Product Overview</h3>
          <p>
            <strong>PixelRestore AI</strong> is an intelligent image reconstruction studio powered by a from-scratch
            <strong> Convolutional Denoising Autoencoder (CDAE)</strong> trained on the official MNIST handwritten digit
            dataset. Given grayscale inputs degraded by additive Gaussian noise, the model suppresses stochastic
            corruption while preserving underlying stroke geometry and contrast.
          </p>
          <h3>Restoration Pipeline</h3>
          <ol>
            <li><strong>Intensity Normalization:</strong> Grayscale <code>28 × 28</code> inputs are scaled to <code>float32</code> values in <code>[0, 1]</code>.</li>
            <li><strong>Noise Modeling:</strong> Controlled zero-mean Gaussian corruption <code>x̃ = clip(x + σ·ε, 0, 1)</code> simulates sensor and channel degradation across intensities <code>σ</code>.</li>
            <li><strong>Latent Feature Encoding:</strong> Two strided pooling blocks with <code>Conv2D</code>, <code>BatchNormalization</code>, and <code>LeakyReLU</code> project noisy inputs into a <code>7 × 7 × 64</code> latent representation.</li>
            <li><strong>Signal Reconstruction:</strong> Transpose-convolutional upsampling and a final <code>Sigmoid</code> layer reconstruct clean pixel intensities optimized via Mean Squared Error (MSE), evaluated quantitatively using <strong>MSE</strong>, <strong>PSNR</strong>, and <strong>SSIM</strong>.</li>
          </ol>
          <h3>Operating Boundaries</h3>
          <ul>
            <li>Pixel-wise MSE optimization estimates the conditional mean, producing subtle edge softening along high-contrast boundaries.</li>
            <li>Under extreme noise clipping (<code>σ ≥ 0.70</code>), fine strokes erased in the input observation introduce natural structural ambiguity.</li>
          </ul>
        </article>
        <section className="integrity-card surface-card">
          <h3>System Integrity Status</h3>
          <DataTable
            columns={[
              { key: "component", label: "Component" },
              { key: "status", label: "Status" },
            ]}
            rows={integrityRows}
          />
          {summary && (
            <p className="dataset-stat-line">
              Test image dimensions: {summary.image_height} × {summary.image_width} × {summary.channels}
            </p>
          )}
          <h3>Local CLI Commands</h3>
          <pre className="code-block">python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000{"\n"}python -m src.evaluate{"\n"}python -m experiments.run_experiments{"\n"}python -m pytest -v</pre>
        </section>
      </div>
    </>
  );
}

function App() {
  const [activeSection, setActiveSection] = useState(() =>
    pathToSection(window.location.pathname),
  );
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const navigateToSection = useCallback((section) => {
    setActiveSection(section);
    const targetPath = sectionToPath(section);
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ section }, "", targetPath);
    }
  }, []);

  useEffect(() => {
    const handlePopState = () => {
      setActiveSection(pathToSection(window.location.pathname));
    };
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  useEffect(() => {
    let active = true;
    getBootstrap()
      .then((result) => {
        if (active) {
          setData(result);
          setLoading(false);
        }
      })
      .catch((requestError) => {
        if (active) {
          setError(requestError.message);
          setLoading(false);
        }
      });
    return () => { active = false; };
  }, []);

  const onModelUpdated = useCallback((model) => {
    setData((current) => current ? { ...current, model } : current);
  }, []);

  let page = null;
  if (data) {
    switch (activeSection) {
      case "Studio":
        page = <StudioPage data={data} onNavigate={navigateToSection} />;
        break;
      case "Reconstruction":
        page = <ReconstructionPage labels={data.test_labels} />;
        break;
      case "Model Lab":
        page = (
          <ModelLabPage
            model={data.model}
            onModelUpdated={onModelUpdated}
            trainingEnabled={data.training_enabled ?? true}
            trainingNotice={data.training_notice ?? ""}
          />
        );
        break;
      case "Performance":
        page = <PerformancePage data={data} />;
        break;
      case "Experiments":
        page = <ExperimentsPage experiments={data.experiments} />;
        break;
      case "About":
        page = <AboutPage model={data.model} assets={data.assets} />;
        break;
      default:
        page = <StudioPage data={data} onNavigate={navigateToSection} />;
    }
  }

  return (
    <div className="app-shell">
      <Navigation active={activeSection} onNavigate={navigateToSection} />
      <main className="page-content">
        {loading && <div className="loading-panel">Loading PixelRestore AI studio…</div>}
        {!loading && error && (
          <div className="startup-error" role="alert">
            <h1>PixelRestore AI is temporarily unavailable</h1>
            <p>{error}</p>
            <button className="button secondary" onClick={() => window.location.reload()} type="button">Retry</button>
          </div>
        )}
        {!loading && !error && page}
      </main>
      <footer className="site-footer">PixelRestore AI · Intelligent Image Reconstruction Studio</footer>
    </div>
  );
}

export default App;
