"""
app.py
Zero-dependency Local Web Application for Medical Insurance Cost Prediction.
Run with: python3 app.py
Open in browser: http://localhost:8000
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from predict import load_model_bundle, predict_cost

MODEL_BUNDLE = load_model_bundle()
METRICS_PATH = os.path.join(PROJECT_ROOT, "outputs", "model_metrics.json")
with open(METRICS_PATH, "r") as f:
    MODEL_METRICS = json.load(f)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Medical Insurance Cost Predictor — AI & ML Regression</title>
  <style>
    :root {
      --primary: #0F4C5C;
      --secondary: #2B7A78;
      --accent: #E36414;
      --bg: #F1F5F9;
      --card: #FFFFFF;
      --text: #0F172A;
      --muted: #475569;
      --border: #E2E8F0;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, var(--primary), var(--secondary));
      color: #fff;
      padding: 28px 20px;
      text-align: center;
    }
    header h1 { margin: 0 0 6px; font-size: 1.9rem; }
    header p { margin: 0; opacity: 0.92; font-size: 0.98rem; }
    .badge-row {
      display: flex; justify-content: center; gap: 12px; flex-wrap: wrap; margin-top: 14px;
    }
    .badge {
      background: rgba(255,255,255,0.16);
      border: 1px solid rgba(255,255,255,0.28);
      padding: 4px 12px; border-radius: 999px; font-size: 0.84rem; font-weight: 600;
    }
    .container {
      max-width: 1020px; margin: 28px auto 48px; padding: 0 18px;
      display: grid; grid-template-columns: 1.25fr 0.95fr; gap: 22px;
    }
    @media (max-width: 820px) { .container { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 24px;
      box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
    }
    .card h2 { margin: 0 0 16px; color: var(--primary); font-size: 1.2rem; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 520px) { .grid-2 { grid-template-columns: 1fr; } }
    label { display: block; font-size: 0.85rem; font-weight: 600; color: var(--muted); margin-bottom: 5px; }
    input, select {
      width: 100%; padding: 9px 11px; border: 1px solid #CBD5E1;
      border-radius: 8px; font-size: 0.95rem; background: #fff;
    }
    input:focus, select:focus { outline: 2px solid var(--secondary); border-color: var(--secondary); }
    button {
      margin-top: 18px; width: 100%; padding: 12px;
      background: var(--primary); color: #fff; border: none; border-radius: 8px;
      font-size: 1rem; font-weight: 700; cursor: pointer; transition: background 0.15s;
    }
    button:hover { background: var(--secondary); }
    .result-box {
      background: #F8FAFC; border: 1px solid var(--border);
      border-left: 5px solid var(--primary); border-radius: 10px; padding: 18px;
      margin-bottom: 16px;
    }
    .cost-big { font-size: 2.2rem; font-weight: 800; color: var(--primary); margin: 4px 0; }
    .cost-sub { color: var(--muted); font-size: 0.95rem; }
    .tier {
      display: inline-block; margin-top: 10px; padding: 4px 12px; border-radius: 999px;
      font-weight: 700; font-size: 0.84rem;
    }
    .tier-low { background: #DCFCE7; color: #166534; }
    .tier-mod { background: #FEF3C7; color: #92400E; }
    .tier-high { background: #FEE2E2; color: #991B1B; }
    ul.drivers { padding-left: 18px; margin: 10px 0 0; font-size: 0.92rem; color: var(--text); }
    .metrics-table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 12px; }
    .metrics-table th, .metrics-table td {
      padding: 8px 6px; border-bottom: 1px solid var(--border); text-align: left;
    }
    .metrics-table th { color: var(--primary); font-weight: 700; }
    .num { text-align: right !important; font-variant-numeric: tabular-nums; }
  </style>
</head>
<body>
  <header>
    <h1>Medical Insurance Cost Prediction</h1>
    <p>AI &amp; Machine Learning Regression Project — Live Interactive Estimator</p>
    <div class="badge-row">
      <span class="badge" id="hdr-model">Best Model: Loading...</span>
      <span class="badge" id="hdr-r2">Test R²: --%</span>
      <span class="badge" id="hdr-cv">5-Fold CV: --%</span>
    </div>
  </header>

  <div class="container">
    <div class="card">
      <h2>Policyholder Profile</h2>
      <form id="predict-form">
        <div class="grid-2">
          <div>
            <label for="age">Age (18–64)</label>
            <input type="number" id="age" min="18" max="64" value="38" required />
          </div>
          <div>
            <label for="sex">Sex</label>
            <select id="sex">
              <option value="female">Female</option>
              <option value="male" selected>Male</option>
            </select>
          </div>
          <div>
            <label for="bmi">Body Mass Index (BMI)</label>
            <input type="number" id="bmi" step="0.1" min="16" max="50" value="27.5" required />
          </div>
          <div>
            <label for="children">Dependents (Children)</label>
            <input type="number" id="children" min="0" max="5" value="1" required />
          </div>
          <div>
            <label for="smoker">Smoking Status</label>
            <select id="smoker">
              <option value="no" selected>Non-Smoker</option>
              <option value="yes">Smoker</option>
            </select>
          </div>
          <div>
            <label for="region">Region</label>
            <select id="region">
              <option value="northeast">Northeast</option>
              <option value="northwest">Northwest</option>
              <option value="southeast">Southeast</option>
              <option value="southwest">Southwest</option>
            </select>
          </div>
          <div>
            <label for="blood_pressure">Blood Pressure</label>
            <select id="blood_pressure">
              <option value="normal" selected>Normal</option>
              <option value="elevated">Elevated</option>
              <option value="hypertension">Hypertension</option>
            </select>
          </div>
          <div>
            <label for="diabetic">Diabetic</label>
            <select id="diabetic">
              <option value="no" selected>No</option>
              <option value="yes">Yes</option>
            </select>
          </div>
          <div>
            <label for="exercise_frequency">Exercise Frequency</label>
            <select id="exercise_frequency">
              <option value="none">None</option>
              <option value="low">Low</option>
              <option value="moderate" selected>Moderate</option>
              <option value="high">High</option>
            </select>
          </div>
          <div>
            <label for="claim_history">Prior Annual Claims (0–5)</label>
            <input type="number" id="claim_history" min="0" max="5" value="1" required />
          </div>
        </div>
        <button type="submit">Predict Annual Insurance Cost</button>
      </form>
    </div>

    <div class="card">
      <h2>Prediction &amp; Risk Breakdown</h2>
      <div class="result-box" id="result-box">
        <div class="cost-sub">Estimated Annual Insurance Cost</div>
        <div class="cost-big" id="annual-cost">$--</div>
        <div class="cost-sub" id="monthly-cost">Monthly equivalent: $--</div>
        <div id="risk-badge"></div>
      </div>

      <div>
        <strong style="font-size:0.9rem; color:var(--primary);">Key Cost Drivers</strong>
        <ul class="drivers" id="drivers-list">
          <li>Submit the form to view predicted cost and risk drivers.</li>
        </ul>
      </div>

      <h2 style="margin-top:22px;">Model Benchmark Summary</h2>
      <table class="metrics-table" id="metrics-table">
        <thead>
          <tr><th>Model</th><th class="num">Test R²</th><th class="num">RMSE</th></tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <script>
    async function loadMetrics() {
      const res = await fetch('/api/metrics');
      const data = await res.json();
      document.getElementById('hdr-model').textContent = 'Best Model: ' + data.best_model;
      document.getElementById('hdr-r2').textContent = 'Test R²: ' + data.best_metrics.test_accuracy_pct + '%';
      document.getElementById('hdr-cv').textContent = '5-Fold CV: ' + data.cv_5fold.mean_r2_pct + '%';

      const tbody = document.querySelector('#metrics-table tbody');
      tbody.innerHTML = '';
      data.all_models.sort((a,b) => b.test_r2 - a.test_r2).forEach(m => {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${m.model}</td><td class="num"><strong>${m.test_accuracy_pct.toFixed(2)}%</strong></td><td class="num">$${Math.round(m.test_rmse).toLocaleString()}</td>`;
        tbody.appendChild(tr);
      });
    }

    async function runPrediction(e) {
      if (e) e.preventDefault();
      const payload = {
        age: Number(document.getElementById('age').value),
        sex: document.getElementById('sex').value,
        bmi: Number(document.getElementById('bmi').value),
        children: Number(document.getElementById('children').value),
        smoker: document.getElementById('smoker').value,
        region: document.getElementById('region').value,
        blood_pressure: document.getElementById('blood_pressure').value,
        diabetic: document.getElementById('diabetic').value,
        exercise_frequency: document.getElementById('exercise_frequency').value,
        claim_history: Number(document.getElementById('claim_history').value),
      };
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      document.getElementById('annual-cost').textContent = '$' + out.predicted_annual_usd.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
      document.getElementById('monthly-cost').textContent = 'Monthly equivalent: $' + out.predicted_monthly_usd.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + ' / mo';

      const tierClass = out.risk_tier === 'Low Risk' ? 'tier-low' : (out.risk_tier === 'Moderate Risk' ? 'tier-mod' : 'tier-high');
      document.getElementById('risk-badge').innerHTML = `<span class="tier ${tierClass}">${out.risk_tier}</span>`;

      const ul = document.getElementById('drivers-list');
      ul.innerHTML = '';
      out.risk_factors.forEach(f => {
        const li = document.createElement('li');
        li.textContent = f;
        ul.appendChild(li);
      });
    }

    document.getElementById('predict-form').addEventListener('submit', runPrediction);
    loadMetrics().then(() => runPrediction());
  </script>
</body>
</html>
"""


class InsuranceHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/metrics":
            self._send_json(MODEL_METRICS)
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
                result = predict_cost(data, MODEL_BUNDLE)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
        else:
            self.send_error(404, "Not Found")

    def log_message(self, format, *args):
        return  # Keep terminal output clean


def run_server(host: str = "127.0.0.1", port: int = 8000):
    server = HTTPServer((host, port), InsuranceHandler)
    print(f"Medical Insurance Cost Predictor Web App running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    run_server(port=port)
