/**
 * server.js — The Express web server for FraudDetect.
 *
 * What does this do?
 *   - Serves the frontend (HTML, CSS, JS, and those plots we generated).
 *   - Listens for POST /api/predict. When it gets one, it spins up predict.py 
 *     in the background, feeds it the data, and sends the answer back to the browser.
 *   - Listens for GET /api/metrics to send the table data over.
 */

const express = require("express");
const { spawn } = require("child_process");
const path = require("path");
const fs = require("fs");

const app = express();
const PORT = 3000;

// Parse incoming JSON bodies
app.use(express.json());

// Serve everything under /public as static files
app.use(express.static(path.join(__dirname, "public")));

/**
 * POST /api/predict
 *
 * Body: { transaction_amount, distance_from_home, time_since_last_trans,
 *         declined_last_24h, avg_amount_ratio, online_transaction,
 *         foreign_transaction }
 *
 * Returns: { is_fraud, risk_percent, confidence, verdict, reasons }
 */
app.post("/api/predict", (req, res) => {
  const features = req.body;

  // Validate that all required fields are present
  const requiredFields = [
    "transaction_amount",
    "distance_from_home",
    "time_since_last_trans",
    "declined_last_24h",
    "avg_amount_ratio",
    "online_transaction",
    "foreign_transaction",
  ];

  for (const field of requiredFields) {
    if (features[field] === undefined || features[field] === null || features[field] === "") {
      return res.status(400).json({ error: `Missing required field: ${field}` });
    }
  }

  // Convert string values from form inputs to numbers
  const numericFeatures = Object.fromEntries(
    Object.entries(features).map(([k, v]) => [k, parseFloat(v)])
  );

  const inputJson = JSON.stringify(numericFeatures);

  // Spawn predict.py as a child process, passing features as a JSON argument.
  // Using spawn (not exec) avoids shell injection and allows streaming stdout.
  const py = spawn("python", ["predict.py", inputJson]);

  let stdout = "";
  let stderr = "";

  py.stdout.on("data", (data) => (stdout += data.toString()));
  py.stderr.on("data", (data) => (stderr += data.toString()));

  py.on("close", (code) => {
    if (code !== 0) {
      console.error("predict.py error:", stderr);
      return res.status(500).json({ error: "Prediction failed", details: stderr });
    }

    try {
      const result = JSON.parse(stdout.trim());
      res.json(result);
    } catch (e) {
      res.status(500).json({ error: "Failed to parse prediction output", raw: stdout });
    }
  });
});

/**
 * GET /api/metrics
 * Returns the model comparison table generated during training.
 */
app.get("/api/metrics", (req, res) => {
  const metricsPath = path.join(__dirname, "public", "metrics.json");

  if (!fs.existsSync(metricsPath)) {
    return res.status(404).json({
      error: "metrics.json not found. Please run: python train.py",
    });
  }

  const metrics = JSON.parse(fs.readFileSync(metricsPath, "utf8"));
  res.json(metrics);
});

app.listen(PORT, () => {
  console.log(`\n✓ Server running → http://localhost:${PORT}`);
  console.log(`  Press Ctrl+C to stop\n`);
});
