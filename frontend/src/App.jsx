
import { useEffect, useState } from "react";
import {
  Activity, AlertCircle, CheckCircle2, ChevronRight, FileImage,
  HeartPulse, Info, LoaderCircle, RefreshCw, ShieldCheck,
  Upload, X, History, LayoutDashboard, BarChart3, FileDown,
  BookOpen, BrainCircuit, Workflow, ShieldAlert, ArrowRight
} from "lucide-react";

import {
  ResponsiveContainer, PieChart, Pie, Cell, Tooltip,
  BarChart, Bar, XAxis, YAxis, CartesianGrid
} from "recharts";

import "./App.css";

// Local development uses localhost.
// For deployment, configure VITE_API_URL with your public backend URL.
const API_URL = (
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");


function InfoPage({ eyebrow, title, icon, children }) {
  return (
    <>
      <section className="welcome-section">
        <div><p className="eyebrow">{eyebrow}</p><h2>{title}</h2></div>
        <div className="welcome-icon">{icon}</div>
      </section>
      <section className="panel info-page-panel">{children}</section>
    </>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState(false);
  const [dragging, setDragging] = useState(false);

  const [activePage, setActivePage] = useState("dashboard");
  const [historyRecords, setHistoryRecords] = useState([]);
  const [totalRecords, setTotalRecords] = useState(0);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  useEffect(() => {
    checkApi();

    const interval = setInterval(checkApi, 10000);

    return () => clearInterval(interval);
  }, []);

  async function checkApi() {
    try {
      const response = await fetch(`${API_URL}/health`);
      setApiOnline(response.ok);
    } catch {
      setApiOnline(false);
    }
  }

  async function loadHistory() {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await fetch(`${API_URL}/history?limit=500`);

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to load history.");
      }

      setHistoryRecords(data.history || []);
      setTotalRecords(data.total_records || 0);
    } catch (err) {
      setHistoryError(
        err.message || "Unable to connect to history API."
      );
    } finally {
      setHistoryLoading(false);
    }
  }

  function openHistory() {
    setActivePage("history");
    loadHistory();
  }

  function openAnalytics() {
    setActivePage("analytics");
    loadHistory();
  }

  function selectFile(selectedFile) {
    if (!selectedFile) return;

    if (!selectedFile.type.startsWith("image/")) {
      setError("Please select a valid image file.");
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);

    selectFile(event.dataTransfer.files?.[0]);
  }

  async function analyzeImage() {
    if (!file) {
      setError("Please upload a chest X-ray image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/predict/xray`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Analysis failed.");
      }

      setResult(data);
      loadHistory();
    } catch (err) {
      setError(
        err.message || "Unable to connect to the backend."
      );
    } finally {
      setLoading(false);
    }
  }

  function clearAnalysis() {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
  }

  function formatPercent(value) {
    if (value === undefined || value === null) return "—";

    const number = Number(value);

    return Number.isFinite(number)
      ? `${number.toFixed(1)}%`
      : "—";
  }

  function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);

    return Number.isNaN(date.getTime())
      ? value
      : date.toLocaleString();
  }

  function getHeatmap() {
    if (!result?.heatmap) return "";

    return result.heatmap.startsWith("data:")
      ? result.heatmap
      : `data:image/png;base64,${result.heatmap}`;
  }

  const prediction = String(
    result?.prediction || ""
  ).toUpperCase();

  const isPneumonia = prediction.includes("PNEUMONIA");

  const probabilities = result?.probabilities || {};

  const pneumoniaCount = historyRecords.filter(item =>
    String(item.prediction).toUpperCase().includes("PNEUMONIA")
  ).length;

  const normalCount = historyRecords.filter(item =>
    String(item.prediction).toUpperCase().includes("NORMAL")
  ).length;

  const pieData = [
    { name: "Pneumonia", value: pneumoniaCount },
    { name: "Normal", value: normalCount }
  ].filter(item => item.value > 0);

  const activityMap = {};

  historyRecords.forEach(item => {
    const date = item.created_at
      ? new Date(item.created_at).toLocaleDateString()
      : "Unknown";

    activityMap[date] = (activityMap[date] || 0) + 1;
  });

  const activityData = Object.entries(activityMap)
    .map(([date, scans]) => ({ date, scans }))
    .reverse();

  return (
    <div className="app-shell">

      <style>{`
        .analytics-grid {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 20px;
          margin-top: 22px;
        }

        .chart-box {
          width: 100%;
          height: 280px;
        }

        .analytics-metrics {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 16px;
          margin-top: 20px;
        }

        .analytics-metric {
          padding: 20px;
          border: 1px solid #e5e9f0;
          border-radius: 13px;
          background: white;
        }

        .analytics-metric span {
          display: block;
          color: #758094;
          font-size: 13px;
          margin-bottom: 10px;
        }

        .analytics-metric strong {
          font-size: 27px;
          color: #26364c;
        }

        .analytics-note {
          color: #7b8495;
          font-size: 12px;
          line-height: 1.6;
          margin-top: 15px;
        }

        .history-table-wrap {
          width: 100%;
          overflow-x: auto;
          border: 1px solid #e7eaf0;
          border-radius: 13px;
          background: white;
        }

        .history-table {
          width: 100%;
          min-width: 900px;
          border-collapse: collapse;
          text-align: left;
        }

        .history-table th {
          background: #f7f9fc;
          color: #667085;
          font-size: 12px;
          padding: 15px;
          text-transform: uppercase;
          white-space: nowrap;
        }

        .history-table td {
          padding: 15px;
          border-top: 1px solid #edf0f4;
          color: #344054;
          font-size: 13px;
        }

        .history-badge {
          display: inline-block;
          border-radius: 20px;
          padding: 6px 10px;
          font-size: 11px;
          font-weight: 700;
        }

        .history-badge.pneumonia {
          background: #fff0ed;
          color: #c34835;
        }

        .history-badge.normal {
          background: #eaf8f0;
          color: #16804b;
        }

        .history-refresh {
          border: 1px solid #dce2eb;
          background: white;
          color: #26364c;
          border-radius: 9px;
          padding: 10px 14px;
          display: inline-flex;
          gap: 8px;
          align-items: center;
          cursor: pointer;
          white-space: nowrap;
        }

        .history-empty {
          text-align: center;
          padding: 40px 15px;
          color: #778196;
        }

        .history-error {
          color: #bd3c32;
          background: #fff1ef;
          padding: 12px;
          border-radius: 9px;
          margin-bottom: 15px;
        }

        .download-report-button {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 9px;
          width: 100%;
          box-sizing: border-box;
          margin-top: 18px;
          padding: 13px 18px;
          border: none;
          border-radius: 10px;
          background: #173b63;
          color: white;
          font-size: 14px;
          font-weight: 600;
          text-decoration: none;
          cursor: pointer;
          transition: background 0.2s ease;
        }

        .download-report-button:hover {
          background: #24568a;
        }

        .download-report-button:focus-visible,
        .history-report-link:focus-visible {
          outline: 3px solid #75a9e0;
          outline-offset: 3px;
        }

        .history-report-link {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          gap: 7px;
          padding: 8px 11px;
          border-radius: 8px;
          background: #edf4fb;
          color: #173b63;
          font-size: 12px;
          font-weight: 700;
          text-decoration: none;
          white-space: nowrap;
        }

        .history-report-link:hover {
          background: #dceafa;
        }

        .history-toolbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 15px;
          margin-bottom: 18px;
        }

        @media(max-width: 750px) {
          .analytics-grid {
            grid-template-columns: 1fr;
          }

          .analytics-metrics {
            grid-template-columns: 1fr;
          }

          .history-toolbar {
            align-items: flex-start;
            flex-direction: column;
          }
        }

        @media(max-width: 480px) {
          .chart-box {
            height: 240px;
          }

          .history-refresh {
            width: 100%;
            justify-content: center;
          }
        }
      `}</style>

      {/* SIDEBAR */}

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <HeartPulse size={25} />
          </div>

          <div>
            <h2>RadiaSense</h2>
            <span>AI Imaging Assistant</span>
          </div>
        </div>

        <div className="sidebar-section-label">
          WORKSPACE
        </div>

        <button
          className={`nav-item ${activePage === "dashboard" ? "active" : ""}`}
          onClick={() => setActivePage("dashboard")}
        >
          <LayoutDashboard size={19} />
          <span>Dashboard</span>
        </button>

        <button
          className={`nav-item ${activePage === "analysis" ? "active" : ""}`}
          onClick={() => setActivePage("analysis")}
        >
          <FileImage size={19} />
          <span>X-ray Analysis</span>
        </button>

        <button
          className={`nav-item ${activePage === "history" ? "active" : ""}`}
          onClick={openHistory}
        >
          <History size={19} />
          <span>Prediction History</span>
        </button>

        <button
          className={`nav-item ${activePage === "analytics" ? "active" : ""}`}
          onClick={openAnalytics}
        >
          <BarChart3 size={19} />
          <span>Analytics</span>
        </button>

        <div className="sidebar-section-label info-nav-label">PROJECT GUIDE</div>

        <button className={`nav-item ${activePage === "about" ? "active" : ""}`} onClick={() => setActivePage("about")}>
          <BookOpen size={19} /><span>About RadiaSense</span>
        </button>
        <button className={`nav-item ${activePage === "workflow" ? "active" : ""}`} onClick={() => setActivePage("workflow")}>
          <Workflow size={19} /><span>How It Works</span>
        </button>
        <button className={`nav-item ${activePage === "model" ? "active" : ""}`} onClick={() => setActivePage("model")}>
          <BrainCircuit size={19} /><span>Model Intelligence</span>
        </button>
        <button className={`nav-item ${activePage === "safety" ? "active" : ""}`} onClick={() => setActivePage("safety")}>
          <ShieldAlert size={19} /><span>Safety & Limitations</span>
        </button>

        <div className="sidebar-bottom">
          <div className="privacy-card">
            <ShieldCheck size={20} />
            <div>
              <strong>Responsible AI</strong>
              <p>
                Experimental research tool. Not for clinical diagnosis.
              </p>
            </div>
          </div>

          <div className="sidebar-version">
            RADIASENSE · VERSION 1.0
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="main-content">

        <header className="topbar">
          <div>
            <div className="breadcrumb">
              Workspace / {{
                dashboard: "Dashboard",
                analysis: "X-ray Analysis",
                history: "Prediction History",
                analytics: "Analytics",
                about: "About RadiaSense",
                workflow: "How It Works",
                model: "Model Intelligence",
                safety: "Safety & Limitations"
              }[activePage] || "Dashboard"}
            </div>

            <h1>
              {{
                dashboard: "Project Dashboard",
                analysis: "Chest X-ray Analysis",
                history: "Prediction History",
                analytics: "Analytics Dashboard",
                about: "About RadiaSense",
                workflow: "How It Works",
                model: "Model Intelligence",
                safety: "Safety & Limitations"
              }[activePage] || "Project Dashboard"}
            </h1>
          </div>

          <div
            className={`api-status ${apiOnline ? "online" : "offline"}`}
            role="status"
            aria-live="polite"
          >
            <span className="status-dot" />
            {apiOnline ? "API Connected" : "API Offline"}
          </div>
        </header>

        {/* ANALYTICS PAGE */}

        {activePage === "dashboard" ? (
          <>
            <section className="welcome-section">
              <div>
                <p className="eyebrow">EXPLAINABLE AI · CHEST X-RAY RESEARCH</p>
                <h2>Welcome to RadiaSense.</h2>
                <p className="welcome-description">
                  An educational AI prototype that explores chest X-ray image classification
                  and visual explanations using a fine-tuned ResNet18 model.
                </p>
                <button className="dashboard-primary-action" onClick={() => setActivePage("analysis")}>
                  Start X-ray analysis <ArrowRight size={17} />
                </button>
              </div>
              <div className="welcome-icon"><HeartPulse size={42} /></div>
            </section>

            <div className="dashboard-stat-grid">
              <div className="dashboard-stat"><span>AI architecture</span><strong>ResNet18</strong><small>Fine-tuned CNN</small></div>
              <div className="dashboard-stat"><span>Supported classes</span><strong>02</strong><small>NORMAL · PNEUMONIA</small></div>
              <div className="dashboard-stat"><span>Test accuracy</span><strong>88.94%</strong><small>Held-out test dataset</small></div>
              <div className="dashboard-stat"><span>Explainability</span><strong>Grad-CAM</strong><small>Visual attention map</small></div>
            </div>

            <section className="panel dashboard-section">
              <div className="panel-heading"><div><h3>Explore the workspace</h3><p>Choose a section to continue.</p></div></div>
              <div className="dashboard-link-grid">
                <button className="dashboard-link-card" onClick={() => setActivePage("analysis")}><FileImage /><strong>X-ray Analysis</strong><span>Upload an image and view the experimental model output.</span><ArrowRight /></button>
                <button className="dashboard-link-card" onClick={openHistory}><History /><strong>Prediction History</strong><span>Review saved analysis records and PDF reports.</span><ArrowRight /></button>
                <button className="dashboard-link-card" onClick={openAnalytics}><BarChart3 /><strong>Analytics</strong><span>Explore scan activity and evaluation metrics.</span><ArrowRight /></button>
                <button className="dashboard-link-card" onClick={() => setActivePage("workflow")}><Workflow /><strong>How It Works</strong><span>Understand the image-processing workflow.</span><ArrowRight /></button>
              </div>
            </section>

            <section className="dashboard-notice">
              <ShieldCheck size={20} />
              <div><strong>Research and education only</strong><p>RadiaSense is not clinically validated. Its output must not guide diagnosis, treatment, or healthcare decisions.</p></div>
            </section>
          </>
        ) : activePage === "about" ? (
          <InfoPage eyebrow="PROJECT OVERVIEW" title="Making AI imaging easier to understand." icon={<BookOpen size={42} />}>
            <p>RadiaSense is an explainable AI research prototype designed to demonstrate how deep-learning techniques can classify chest X-ray images into two dataset categories: NORMAL and PNEUMONIA.</p>
            <div className="guide-grid">
              <article className="guide-card"><strong>Purpose</strong><p>Provide an educational interface for experimenting with chest X-ray image classification.</p></article>
              <article className="guide-card"><strong>Core model</strong><p>A fine-tuned ResNet18 convolutional neural network implemented with PyTorch.</p></article>
              <article className="guide-card"><strong>Explainability</strong><p>Grad-CAM generates a visual heatmap to show image regions that influenced the model output.</p></article>
              <article className="guide-card"><strong>Application</strong><p>Demonstrates an end-to-end AI workflow with a React interface, FastAPI backend, and SQLite history.</p></article>
            </div>
            <p className="guide-footnote">The prototype is intended for academic demonstration and experimentation, not clinical use.</p>
          </InfoPage>
        ) : activePage === "workflow" ? (
          <InfoPage eyebrow="SYSTEM WORKFLOW" title="From image upload to visual explanation." icon={<Workflow size={42} />}>
            <div className="workflow-list">
              <div className="workflow-step"><span>01</span><div><strong>Image upload</strong><p>The user selects a chest X-ray image in PNG or JPEG format.</p></div></div>
              <div className="workflow-step"><span>02</span><div><strong>API request</strong><p>The React frontend sends the image to the FastAPI prediction endpoint using a multipart form request.</p></div></div>
              <div className="workflow-step"><span>03</span><div><strong>Preprocessing</strong><p>The backend loads and resizes the image, converts it to a tensor, and applies the model's image normalization.</p></div></div>
              <div className="workflow-step"><span>04</span><div><strong>Model inference</strong><p>The fine-tuned ResNet18 model produces class scores, which are converted into probabilities.</p></div></div>
              <div className="workflow-step"><span>05</span><div><strong>Grad-CAM explanation</strong><p>A Grad-CAM heatmap visualizes image regions that contributed to the model's output.</p></div></div>
              <div className="workflow-step"><span>06</span><div><strong>Save and report</strong><p>The result is stored in SQLite and can be reviewed in history or exported as a PDF report.</p></div></div>
            </div>
            <p className="guide-footnote">The heatmap is an explanation aid, not evidence that a disease is present or absent.</p>
          </InfoPage>
        ) : activePage === "model" ? (
          <InfoPage eyebrow="MODEL INFORMATION" title="A compact deep-learning pipeline." icon={<BrainCircuit size={42} />}>
            <div className="model-highlight"><span>Architecture</span><strong>ResNet18 · Fine-tuned</strong><small>PyTorch · CPU inference · 192 × 192 input</small></div>
            <div className="guide-grid">
              <article className="guide-card"><strong>Classification labels</strong><p>NORMAL and PNEUMONIA, matching the two classes used in the current dataset and model checkpoint.</p></article>
              <article className="guide-card"><strong>Input preparation</strong><p>Images are resized, converted to tensors, and normalized before inference.</p></article>
              <article className="guide-card"><strong>Explainability method</strong><p>Grad-CAM uses the final ResNet18 convolutional stage to produce an attention visualization.</p></article>
              <article className="guide-card"><strong>Evaluation context</strong><p>Metrics below are experimental results on the project's held-out test split; they do not establish clinical performance.</p></article>
            </div>
            <div className="analytics-metrics">
              <div className="analytics-metric"><span>Test accuracy</span><strong>88.94%</strong></div>
              <div className="analytics-metric"><span>Macro F1-score</span><strong>87.45%</strong></div>
              <div className="analytics-metric"><span>Balanced accuracy</span><strong>85.68%</strong></div>
            </div>
            <p className="guide-footnote">Class-level test results: NORMAL — precision 97.14%, recall 72.65%, F1 83.13% (234 images); PNEUMONIA — precision 85.75%, recall 98.72%, F1 91.78% (390 images).</p>
          </InfoPage>
        ) : activePage === "safety" ? (
          <InfoPage eyebrow="RESPONSIBLE AI" title="Understand the limitations before interpreting results." icon={<ShieldAlert size={42} />}>
            <div className="safety-callout"><ShieldAlert size={22} /><div><strong>Not for clinical diagnosis</strong><p>RadiaSense is an experimental educational prototype. It is not clinically validated and must not be used to diagnose, treat, triage, or make healthcare decisions.</p></div></div>
            <div className="guide-grid">
              <article className="guide-card"><strong>Limited scope</strong><p>The current model handles chest X-ray images and predicts only the two trained dataset classes.</p></article>
              <article className="guide-card"><strong>Dataset dependence</strong><p>Performance may change with image quality, patient populations, scanners, acquisition settings, and data distributions.</p></article>
              <article className="guide-card"><strong>Confidence is not certainty</strong><p>Model probabilities are not calibrated medical certainty and should not be interpreted as a diagnosis.</p></article>
              <article className="guide-card"><strong>Grad-CAM limitations</strong><p>Highlighted regions are approximate model explanations. They do not prove the presence, location, or cause of disease.</p></article>
            </div>
            <p className="guide-footnote">For any health concern, consult a qualified healthcare professional and rely on appropriate clinical assessment.</p>
          </InfoPage>
        ) : activePage === "analytics" ? (
          <>
            <section className="welcome-section">
              <div>
                <p className="eyebrow">
                  RADIASENSE · MODEL INSIGHTS
                </p>

                <h2>Understand your scan activity.</h2>

                <p className="welcome-description">
                  Explore saved predictions and measured model performance.
                </p>
              </div>

              <div className="welcome-icon">
                <Activity size={42} />
              </div>
            </section>

            {historyError && (
              <div className="history-error" role="alert">
                {historyError}
              </div>
            )}

            <div className="analytics-metrics">
              <div className="analytics-metric">
                <span>Total saved scans</span>
                <strong>{totalRecords}</strong>
              </div>

              <div className="analytics-metric">
                <span>Pneumonia predictions</span>
                <strong>{pneumoniaCount}</strong>
              </div>

              <div className="analytics-metric">
                <span>Normal predictions</span>
                <strong>{normalCount}</strong>
              </div>
            </div>

            <div className="analytics-grid">

              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Prediction distribution</h3>
                    <p>Based on the loaded saved records.</p>
                  </div>
                </div>

                {historyLoading ? (
                  <div className="history-empty">
                    Loading chart...
                  </div>
                ) : pieData.length ? (
                  <div className="chart-box">
                    <ResponsiveContainer>
                      <PieChart>
                        <Pie
                          data={pieData}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          outerRadius={90}
                          label
                        >
                          <Cell fill="#e87968" />
                          <Cell fill="#39a879" />
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="history-empty">
                    No prediction records yet.
                  </div>
                )}
              </section>

              <section className="panel">
                <div className="panel-heading">
                  <div>
                    <h3>Scan activity</h3>
                    <p>Saved scans grouped by date.</p>
                  </div>

                  <button
                    className="history-refresh"
                    onClick={loadHistory}
                  >
                    <RefreshCw size={15} />
                    Refresh
                  </button>
                </div>

                {historyLoading ? (
                  <div className="history-empty">
                    Loading chart...
                  </div>
                ) : activityData.length ? (
                  <div className="chart-box">
                    <ResponsiveContainer>
                      <BarChart data={activityData}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="date" />
                        <YAxis allowDecimals={false} />
                        <Tooltip />
                        <Bar
                          dataKey="scans"
                          fill="#4389c8"
                          radius={[5, 5, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="history-empty">
                    No scan activity yet.
                  </div>
                )}
              </section>

            </div>

            <section className="panel" style={{ marginTop: 22 }}>
              <div className="panel-heading">
                <div>
                  <h3>Improved ResNet18 model performance</h3>
                  <p>Measured on the held-out test dataset.</p>
                </div>
              </div>

              <div className="analytics-metrics">
                <div className="analytics-metric">
                  <span>Test accuracy</span>
                  <strong>88.94%</strong>
                </div>

                <div className="analytics-metric">
                  <span>Macro F1-score</span>
                  <strong>87.45%</strong>
                </div>

                <div className="analytics-metric">
                  <span>Balanced accuracy</span>
                  <strong>85.68%</strong>
                </div>
              </div>

              <div
                className="history-table-wrap"
                style={{ marginTop: 20 }}
              >
                <table className="history-table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-score</th>
                      <th>Test images</th>
                    </tr>
                  </thead>

                  <tbody>
                    <tr>
                      <td>NORMAL</td>
                      <td>97.14%</td>
                      <td>72.65%</td>
                      <td>83.13%</td>
                      <td>234</td>
                    </tr>

                    <tr>
                      <td>PNEUMONIA</td>
                      <td>85.75%</td>
                      <td>98.72%</td>
                      <td>91.78%</td>
                      <td>390</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <p className="analytics-note">
                Test confusion matrix: 170 NORMAL correctly classified,
                64 NORMAL classified as PNEUMONIA, 5 PNEUMONIA classified
                as NORMAL, and 385 PNEUMONIA correctly classified.
                These are experimental dataset results, not clinical validation.
              </p>
            </section>
          </>

        ) : activePage === "history" ? (

          /* HISTORY PAGE */

          <>
            <section className="welcome-section">
              <div>
                <p className="eyebrow">
                  RADIASENSE · RECORD MANAGEMENT
                </p>

                <h2>Your previous X-ray analyses.</h2>

                <p className="welcome-description">
                  Review saved predictions and download individual PDF reports.
                </p>
              </div>

              <div className="welcome-icon">
                <History size={42} />
              </div>
            </section>

            <div className="analytics-metrics">
              <div className="analytics-metric">
                <span>Total saved scans</span>
                <strong>{totalRecords}</strong>
              </div>

              <div className="analytics-metric">
                <span>Pneumonia predictions</span>
                <strong>{pneumoniaCount}</strong>
              </div>

              <div className="analytics-metric">
                <span>Normal predictions</span>
                <strong>{normalCount}</strong>
              </div>
            </div>

            <section className="panel" style={{ marginTop: 22 }}>
              <div className="history-toolbar">
                <div>
                  <h3>Saved prediction records</h3>
                  <p>
                    Download a PDF report for any saved scan.
                  </p>
                </div>

                <button
                  className="history-refresh"
                  onClick={loadHistory}
                  disabled={historyLoading}
                >
                  {historyLoading ? (
                    <LoaderCircle className="spin" size={15} />
                  ) : (
                    <RefreshCw size={15} />
                  )}
                  {historyLoading ? "Loading..." : "Refresh history"}
                </button>
              </div>

              {historyError && (
                <div className="history-error" role="alert">
                  {historyError}
                </div>
              )}

              {historyLoading ? (
                <div className="history-empty">
                  Loading saved records...
                </div>
              ) : historyRecords.length === 0 ? (
                <div className="history-empty">
                  No saved predictions found.
                  <p>Upload and analyze an X-ray to create your first record.</p>
                </div>
              ) : (
                <div className="history-table-wrap">
                  <table className="history-table">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Filename</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                        <th>Normal</th>
                        <th>Pneumonia</th>
                        <th>Date and time</th>
                        <th>PDF report</th>
                      </tr>
                    </thead>

                    <tbody>
                      {historyRecords.map(item => {
                        const pneumonia = String(item.prediction)
                          .toUpperCase()
                          .includes("PNEUMONIA");

                        return (
                          <tr key={item.id}>
                            <td>#{item.id}</td>

                            <td>{item.filename}</td>

                            <td>
                              <span
                                className={`history-badge ${
                                  pneumonia ? "pneumonia" : "normal"
                                }`}
                              >
                                {item.prediction}
                              </span>
                            </td>

                            <td>{formatPercent(item.confidence)}</td>

                            <td>
                              {formatPercent(item.normal_probability)}
                            </td>

                            <td>
                              {formatPercent(item.pneumonia_probability)}
                            </td>

                            <td>{formatDate(item.created_at)}</td>

                            <td>
                              <a
                                className="history-report-link"
                                href={`${API_URL}/reports/${item.id}`}
                                target="_blank"
                                rel="noopener noreferrer"
                                aria-label={`Download PDF report for scan ${item.id}`}
                              >
                                <FileDown size={15} />
                                Download
                              </a>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>

        ) : (

          /* X-RAY ANALYSIS PAGE */

          <>
            <section className="welcome-section">
              <div>
                <p className="eyebrow">
                  EXPLAINABLE AI · MEDICAL IMAGING
                </p>

                <h2>Analyze chest X-rays with AI assistance.</h2>

                <p className="welcome-description">
                  Upload an image to receive an experimental model prediction
                  and visual explanation using Grad-CAM.
                </p>
              </div>

              <div className="welcome-icon">
                <Activity size={42} />
              </div>
            </section>

            <div className="content-grid">

              {/* UPLOAD PANEL */}

              <section className="panel upload-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Upload X-ray</h3>
                    <p>Select a chest X-ray image for analysis.</p>
                  </div>

                  <div className="heading-icon">
                    <Upload size={20} />
                  </div>
                </div>

                {!preview ? (
                  <label
                    className={`upload-zone ${dragging ? "dragging" : ""}`}
                    onDragOver={event => {
                      event.preventDefault();
                      setDragging(true);
                    }}
                    onDragLeave={() => setDragging(false)}
                    onDrop={handleDrop}
                  >
                    <input
                      type="file"
                      accept="image/png,image/jpeg,image/jpg"
                      aria-label="Choose chest X-ray image"
                      onChange={event =>
                        selectFile(event.target.files?.[0])
                      }
                      hidden
                    />

                    <div className="upload-icon">
                      <Upload size={27} />
                    </div>

                    <strong>Drop your X-ray image here</strong>
                    <span>or click to browse files</span>
                    <small>
                      Supported image formats: PNG, JPG, JPEG
                    </small>
                  </label>
                ) : (
                  <div className="preview-container">
                    <div className="preview-top">
                      <span>
                        <FileImage size={16} />
                        Image preview
                      </span>

                      <button
                        className="icon-button"
                        onClick={clearAnalysis}
                        aria-label="Remove selected image"
                      >
                        <X size={18} />
                      </button>
                    </div>

                    <img
                      src={preview}
                      alt="Uploaded chest X-ray preview"
                    />

                    <p className="file-name">{file?.name}</p>
                  </div>
                )}

                {error && (
                  <div className="error-message" role="alert">
                    <AlertCircle size={18} />
                    <span>{error}</span>
                  </div>
                )}

                <button
                  className="analyze-button"
                  onClick={analyzeImage}
                  disabled={!file || loading || !apiOnline}
                >
                  {loading ? (
                    <>
                      <LoaderCircle className="spin" size={19} />
                      Analyzing image...
                    </>
                  ) : (
                    <>
                      Analyze X-ray
                      <ChevronRight size={19} />
                    </>
                  )}
                </button>

                <button
                  className="reset-button"
                  onClick={clearAnalysis}
                >
                  <RefreshCw size={16} />
                  Clear analysis
                </button>
              </section>

              {/* RESULT PANEL */}

              <section className="panel result-panel">
                <div className="panel-heading">
                  <div>
                    <h3>AI Analysis Results</h3>
                    <p>
                      Prediction generated by the trained model.
                    </p>
                  </div>

                  <div className="heading-icon">
                    <Activity size={20} />
                  </div>
                </div>

                {!result ? (
                  <div className="empty-state">
                    <div className="empty-icon">
                      <HeartPulse size={34} />
                    </div>

                    <h3>Waiting for an image</h3>

                    <p>
                      Upload a chest X-ray and select Analyze X-ray to view
                      the model's output here.
                    </p>
                  </div>
                ) : (
                  <div className="results-content">

                    <div
                      className={`prediction-card ${
                        isPneumonia ? "warning" : "normal"
                      }`}
                    >
                      <div className="prediction-symbol">
                        {isPneumonia
                          ? <AlertCircle size={25} />
                          : <CheckCircle2 size={25} />
                        }
                      </div>

                      <div>
                        <span>MODEL PREDICTION</span>
                        <h2>
                          {prediction || "RESULT UNAVAILABLE"}
                        </h2>
                      </div>
                    </div>

                    <div className="confidence-card">
                      <div className="metric-heading">
                        <span>Prediction confidence</span>
                        <strong>
                          {formatPercent(result.confidence)}
                        </strong>
                      </div>

                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{
                            width: `${Math.min(
                              100,
                              Math.max(0, Number(result.confidence) || 0)
                            )}%`
                          }}
                        />
                      </div>
                    </div>

                    <div className="probability-section">
                      <h4>Class probabilities</h4>

                      {Object.entries(probabilities).map(([label, value]) => (
                        <div className="probability-row" key={label}>
                          <div>
                            <span>{label}</span>
                            <strong>{formatPercent(value)}</strong>
                          </div>

                          <div className="progress-track">
                            <div
                              className="progress-fill probability-fill"
                              style={{
                                width: `${Math.min(
                                  100,
                                  Math.max(0, Number(value) || 0)
                                )}%`
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {result.explanation && (
                      <div className="explanation-note">
                        <Info size={17} />
                        <p>{result.explanation}</p>
                      </div>
                    )}

                    {result.history_id && (
                      <a
                        className="download-report-button"
                        href={`${API_URL}/reports/${result.history_id}`}
                        target="_blank"
                        rel="noopener noreferrer"
                      >
                        <FileDown size={19} />
                        Download PDF Report
                      </a>
                    )}

                  </div>
                )}
              </section>
            </div>

            {/* GRAD-CAM HEATMAP */}

            {result && (
              <section className="panel heatmap-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Grad-CAM Explainability</h3>
                    <p>
                      Visual representation of image regions influencing the model.
                    </p>
                  </div>

                  <span className="heatmap-tag">
                    AI EXPLANATION
                  </span>
                </div>

                {getHeatmap() ? (
                  <div className="heatmap-content">
                    <div className="heatmap-image-wrap">
                      <img
                        src={getHeatmap()}
                        alt="Grad-CAM heatmap overlay"
                      />
                    </div>

                    <div className="heatmap-description">
                      <h4>Model attention visualization</h4>

                      <p>
                        Grad-CAM highlights image regions that contributed to
                        the model's prediction. Highlighted areas are not proof
                        of disease and must not be used alone to make medical decisions.
                      </p>
                    </div>
                  </div>
                ) : (
                  <p className="no-heatmap">
                    No heatmap was returned by the API.
                  </p>
                )}
              </section>
            )}
          </>
        )}

        {/* DISCLAIMER */}

        <footer className="disclaimer">
          <Info size={18} />

          <p>
            <strong>Research prototype only:</strong> RadiaSense is an
            experimental educational AI project. It is not clinically
            validated and must not be used to diagnose, treat, or make
            healthcare decisions. Consult a qualified medical professional.
          </p>
        </footer>

      </main>
    </div>
  );
}

export default App;
