/**
 * main.js — Frontend controller for FraudGuard.
 *
 * Responsibilities:
 *   - Tab navigation
 *   - Preset population
 *   - Form submission via fetch API
 *   - Result rendering (verdict, risk bar, scores, reasons)
 *   - Model metrics table population
 */

// ── Tab Navigation ─────────────────────────────────────────────────────────
function showTab(tabName) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));

  document.getElementById(`tab-${tabName}`).classList.add("active");
  document.getElementById(`nav-${tabName}`).classList.add("active");

  // Load metrics when the insights tab is first opened
  if (tabName === "insights") loadMetrics();
}


// ── Sample Test Case Presets ────────────────────────────────────────────────
const PRESETS = {
  coffee: {
    label: "Normal Coffee Shop Purchase",
    transaction_amount: 12.5,
    distance_from_home: 1.2,
    time_since_last_trans: 480,
    declined_last_24h: 0,
    avg_amount_ratio: 0.8,
    online_transaction: "0",
    foreign_transaction: "0",
  },
  travel: {
    label: "Impossible Travel Velocity",
    transaction_amount: 340.0,
    distance_from_home: 460.0,
    time_since_last_trans: 3,
    declined_last_24h: 0,
    avg_amount_ratio: 3.2,
    online_transaction: "0",
    foreign_transaction: "1",
  },
  testing: {
    label: "Card Testing Pattern",
    transaction_amount: 85.0,
    distance_from_home: 22.0,
    time_since_last_trans: 45,
    declined_last_24h: 4,
    avg_amount_ratio: 6.1,
    online_transaction: "1",
    foreign_transaction: "0",
  },
  drain: {
    label: "High-Value Drain",
    transaction_amount: 3500.0,
    distance_from_home: 18.0,
    time_since_last_trans: 220,
    declined_last_24h: 1,
    avg_amount_ratio: 72.0,
    online_transaction: "1",
    foreign_transaction: "0",
  },
};

function loadPreset(key) {
  const preset = PRESETS[key];
  if (!preset) return;

  // Populate form fields
  document.getElementById("transaction_amount").value = preset.transaction_amount;
  document.getElementById("distance_from_home").value = preset.distance_from_home;
  document.getElementById("time_since_last_trans").value = preset.time_since_last_trans;
  document.getElementById("declined_last_24h").value = preset.declined_last_24h;
  document.getElementById("avg_amount_ratio").value = preset.avg_amount_ratio;
  document.getElementById("online_transaction").value = preset.online_transaction;
  document.getElementById("foreign_transaction").value = preset.foreign_transaction;

  // Highlight active preset button
  document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active-preset"));
  document.getElementById(`preset-${key}`).classList.add("active-preset");

  // Auto-submit after a brief delay so the user can see the fields populate
  setTimeout(() => submitPrediction(), 300);
}


// ── Form Submission ─────────────────────────────────────────────────────────
function handleSubmit(event) {
  event.preventDefault();
  submitPrediction();
}

async function submitPrediction() {
  const btnText = document.getElementById("btn-text");
  const btnLoader = document.getElementById("btn-loader");
  const submitBtn = document.getElementById("submit-btn");

  // Show loading state
  btnText.classList.add("hidden");
  btnLoader.classList.remove("hidden");
  submitBtn.disabled = true;

  const payload = {
    transaction_amount: document.getElementById("transaction_amount").value,
    distance_from_home: document.getElementById("distance_from_home").value,
    time_since_last_trans: document.getElementById("time_since_last_trans").value,
    declined_last_24h: document.getElementById("declined_last_24h").value,
    avg_amount_ratio: document.getElementById("avg_amount_ratio").value,
    online_transaction: document.getElementById("online_transaction").value,
    foreign_transaction: document.getElementById("foreign_transaction").value,
  };

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || "Server error");
    }

    const result = await response.json();
    renderResult(result);
  } catch (error) {
    alert(`Prediction failed: ${error.message}`);
  } finally {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
    submitBtn.disabled = false;
  }
}


// ── Result Rendering ────────────────────────────────────────────────────────
function renderResult(result) {
  const panel = document.getElementById("result-panel");
  const verdict = document.getElementById("verdict-badge");
  const riskPercent = document.getElementById("risk-percent");
  const confidenceVal = document.getElementById("confidence-val");
  const riskBar = document.getElementById("risk-bar");
  const reasonsList = document.getElementById("reasons-list");

  // Verdict badge
  verdict.textContent = result.verdict;
  verdict.className = "verdict-badge " + (result.is_fraud ? "verdict-fraud" : "verdict-genuine");

  // Score cards
  riskPercent.textContent = `${result.risk_percent}%`;
  confidenceVal.textContent = result.confidence;

  // Risk bar colour and width
  const risk = result.risk_percent;
  let barColor;
  if (risk >= 70) barColor = "#f87171";       // red
  else if (risk >= 40) barColor = "#f59e0b";  // amber
  else barColor = "#4ade80";                  // green

  riskBar.style.width = `${risk}%`;
  riskBar.style.background = barColor;

  // Reasons list
  reasonsList.innerHTML = "";
  result.reasons.forEach((reason) => {
    const li = document.createElement("li");
    const isPositive = reason.toLowerCase().includes("normal parameters");
    if (isPositive) li.classList.add("reason-ok");
    li.textContent = reason;
    reasonsList.appendChild(li);
  });

  // Reveal panel
  panel.classList.remove("hidden");
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}


// ── Metrics Table ───────────────────────────────────────────────────────────
let metricsLoaded = false;

async function loadMetrics() {
  if (metricsLoaded) return;

  const tbody = document.getElementById("metrics-body");

  try {
    const response = await fetch("/api/metrics");

    if (!response.ok) {
      tbody.innerHTML = `<tr><td colspan="6" class="loading-row">
        Run <code>python train.py</code> to generate metrics.
      </td></tr>`;
      return;
    }

    const metrics = await response.json();
    const models = Object.keys(metrics);

    // Find the best model by PR-AUC to highlight it
    const bestModel = models.reduce((best, m) =>
      metrics[m].pr_auc > metrics[best].pr_auc ? m : best
    , models[0]);

    tbody.innerHTML = "";

    models.forEach((name) => {
      const m = metrics[name];
      const isBest = name === bestModel;
      const tr = document.createElement("tr");
      if (isBest) tr.classList.add("best-row");

      tr.innerHTML = `
        <td>${name}${isBest ? " ★" : ""}</td>
        <td>${(m.precision * 100).toFixed(1)}%</td>
        <td>${(m.recall * 100).toFixed(1)}%</td>
        <td>${(m.f1 * 100).toFixed(1)}%</td>
        <td>${m.roc_auc.toFixed(3)}</td>
        <td>${m.pr_auc.toFixed(3)}</td>
      `;

      tbody.appendChild(tr);
    });

    metricsLoaded = true;
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6" class="loading-row">Could not load metrics.</td></tr>`;
  }
}

// ── Lightbox (Image Zoom) ───────────────────────────────────────────────────
function openLightbox(src, title) {
  const lightbox = document.getElementById("lightbox");
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-title").textContent = title;
  lightbox.classList.add("open");
  // Prevent body scrolling while lightbox is open
  document.body.style.overflow = "hidden";
}

function closeLightbox() {
  const lightbox = document.getElementById("lightbox");
  lightbox.classList.remove("open");
  // Restore body scrolling
  document.body.style.overflow = "";
}

// Close lightbox on Escape key
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeLightbox();
  }
});

