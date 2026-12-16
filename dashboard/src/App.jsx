import { useCallback, useEffect, useState } from "react";
import "./App.css";
import "./phase3.css";
import "./phase4.css";

const API = "http://127.0.0.1:8000";

// -------------------- API REQUEST HELPER --------------------

async function request(path, options = {}, token = "") {
  const response = await fetch(`${API}${path}`, {
    ...options,
    headers: {
      ...(options.body ? { "Content-Type": "application/json" } : {}),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...options.headers,
    },
  });

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : `Request failed (${response.status})`
    );
  }

  return data;
}

// -------------------- UTILITY FUNCTIONS --------------------

function array(value) {
  if (Array.isArray(value)) return value;
  if (value == null || value === "") return [];
  return [value];
}

function display(value) {
  if (value == null || value === "") return "Not available";
  if (typeof value === "object") {
    return JSON.stringify(value, null, 2);
  }
  return String(value);
}

function confidence(value) {
  if (value == null || value === "") return "Not available";

  const number = Number(value);

  if (!Number.isFinite(number)) return String(value);

  return `${Math.round(number <= 1 ? number * 100 : number)}%`;
}

function getRows(data) {
  if (Array.isArray(data)) return data;
  if (Array.isArray(data?.items)) return data.items;
  if (Array.isArray(data?.results)) return data.results;
  if (Array.isArray(data?.datasets)) return data.datasets;
  if (Array.isArray(data?.data)) return data.data;
  return [];
}


// Parse CSV safely (including quoted commas and escaped quotes).
function parseCsvText(text) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ""; }
    else if (ch === '\n') { row.push(cell.replace(/\r$/, "")); if (row.some(v => v !== "")) rows.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell.length || row.length) { row.push(cell.replace(/\r$/, "")); if (row.some(v => v !== "")) rows.push(row); }
  if (!rows.length) return [];
  const headers = rows.shift().map(h => h.trim());
  return rows.map(values => Object.fromEntries(headers.map((key, i) => [key, values[i] ?? ""])));
}

// -------------------- MAIN APPLICATION --------------------

function App() {
  const [token, setToken] = useState("");
  const [activeSection, setActiveSection] = useState("overview");
  const [username, setUsername] = useState("admin");
  const [password, setPassword] = useState("");
  const [loginLoading, setLoginLoading] = useState(false);

  const [overview, setOverview] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [investigations, setInvestigations] = useState([]);
  const [responseActions, setResponseActions] = useState([]);
  const [auditLogs, setAuditLogs] = useState([]);
  const [selectedAlertId, setSelectedAlertId] = useState(null);
  const [alertDetails, setAlertDetails] = useState(null);
  const [investigation, setInvestigation] = useState(null);

  const [loading, setLoading] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [savingWorkflow, setSavingWorkflow] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [workflowChoice, setWorkflowChoice] = useState("NEW");
  const [alertSearch, setAlertSearch] = useState("");
  const [severityFilter, setSeverityFilter] = useState("ALL");

  // Dataset Management (authenticated Dataset API)
  const [datasets, setDatasets] = useState([]);
  const [datasetFile, setDatasetFile] = useState(null);
  const [selectedDataset, setSelectedDataset] = useState(null);
  const [datasetPredictions, setDatasetPredictions] = useState([]);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [datasetBusy, setDatasetBusy] = useState(false);
  const [datasetError, setDatasetError] = useState("");
  const [datasetMessage, setDatasetMessage] = useState("");
  const [detectionData, setDetectionData] = useState(null);
  const [attackInvestigations, setAttackInvestigations] = useState([]);
  const [detectionSearch, setDetectionSearch] = useState("");
  const [analyticsComparisons, setAnalyticsComparisons] = useState([]);
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [analyticsMessage, setAnalyticsMessage] = useState("");

  // Phase 5: authenticated live packet-capture monitoring
  const [liveStatus, setLiveStatus] = useState(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveError, setLiveError] = useState("");
  const [liveMessage, setLiveMessage] = useState("");

  // -------------------- LOGIN --------------------

  async function login(event) {
    event.preventDefault();

    setLoginLoading(true);
    setError("");
    setMessage("");

    try {
      const data = await request("/auth/login", {
        method: "POST",
        headers: {
          "Content-Type": "application/x-www-form-urlencoded",
        },
        body: new URLSearchParams({ username, password }),
      });

      if (!data.access_token) {
        throw new Error("Login response did not contain an access token.");
      }

      setToken(data.access_token);
      setPassword("");
      setMessage("Signed in successfully.");
    } catch (err) {
      setError(`Login failed: ${err.message}`);
    } finally {
      setLoginLoading(false);
    }
  }

  // -------------------- LOAD DASHBOARD DATA --------------------

  const loadOverview = useCallback(async () => {
    if (!token) return;

    setLoading(true);
    setError("");

    try {
      const [
        overviewData,
        incidentData,
        investigationData,
        responseActionData,
        auditLogData,
      ] = await Promise.all([
        request("/api/security/overview", {}, token),
        request("/incidents", {}, token),
        request("/investigations", {}, token),
        request("/response-actions", {}, token),
        request("/audit-logs", {}, token).catch(() => []),
      ]);

      const incidentRows = getRows(incidentData);
      const investigationRows = getRows(investigationData);
      const responseActionRows = getRows(responseActionData);
      const auditLogRows = getRows(auditLogData);

      setOverview(overviewData);
      setInvestigations(investigationRows);
      setResponseActions(responseActionRows);
      setAuditLogs(auditLogRows);

      const alertRows = incidentRows.map((incident) => {
        const linkedInvestigation = investigationRows.find(
          (item) => Number(item.incident_id) === Number(incident.id)
        );
        return {
          ...incident,
          alert_id: incident.id,
          detection_confidence: incident.confidence,
          investigation_id: linkedInvestigation?.id ?? null,
          processing_status:
            linkedInvestigation?.processing_status ?? "NOT_STARTED",
          workflow_status:
            linkedInvestigation?.workflow_status ?? "NEW",
          report_data: linkedInvestigation?.report_data ?? {},
        };
      });

      // Keep Security Alerts focused on the selected dataset when one has
      // completed investigation; fall back to all historical incidents otherwise.
      let datasetAlertRows = [];
      if (selectedDataset?.dataset_id) {
        try {
          const datasetAlertData = await request(
            `/api/v1/datasets/${encodeURIComponent(selectedDataset.dataset_id)}/alerts`,
            {},
            token
          );
          datasetAlertRows = getRows(datasetAlertData.alerts);
        } catch (datasetAlertError) {
          console.warn("Could not load dataset-specific alerts:", datasetAlertError);
        }
      }

      const mergedAlerts = datasetAlertRows.length
        ? datasetAlertRows
        : alertRows;
      setAlerts(mergedAlerts);

      if (
        selectedAlertId != null &&
        !alertRows.some(
          (item) => Number(item.alert_id) === Number(selectedAlertId)
        )
      ) {
        setSelectedAlertId(null);
        setAlertDetails(null);
        setInvestigation(null);
      } else if (selectedAlertId != null) {
        const refreshedAlert = alertRows.find(
          (item) => Number(item.alert_id) === Number(selectedAlertId)
        );

        if (refreshedAlert) {
          const linkedInvestigation = investigationRows.find(
            (item) =>
              Number(item.incident_id) ===
              Number(refreshedAlert.alert_id)
          );

          if (
            investigation &&
            linkedInvestigation &&
            Number(investigation.id) === Number(linkedInvestigation.id)
          ) {
            setInvestigation((previous) => ({
              ...previous,
              processing_status:
                linkedInvestigation.processing_status,
              workflow_status: linkedInvestigation.workflow_status,
            }));

            setWorkflowChoice(
              linkedInvestigation.workflow_status ?? "NEW"
            );
          }
        }
      }
    } catch (err) {
      setError(`Could not load security data: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [token, selectedAlertId, investigation, selectedDataset?.dataset_id]);

  // -------------------- SELECT ALERT --------------------

  async function selectAlert(selectedAlert) {
    setSelectedAlertId(selectedAlert.alert_id);
    setAlertDetails(null);
    setInvestigation(null);
    setWorkflowChoice("NEW");
    setDetailLoading(true);
    setError("");
    setMessage("");

    try {
      // Fetch the latest incident details.
      const detail = await request(
        `/incidents/${encodeURIComponent(selectedAlert.alert_id)}`,
        {},
        token
      );

      // Find the investigation linked to this incident.
      // Refresh the list before resolving the linked report. This also
      // covers alerts created by the most recent dataset investigation.
      const latestInvestigationRows = getRows(
        await request("/investigations", {}, token)
      );
      setInvestigations(latestInvestigationRows);

      const linkedInvestigation = latestInvestigationRows.find(
        (item) => Number(item.incident_id) === Number(detail.id)
      );

      const linkedReport = linkedInvestigation?.report_data ?? {};
      setAlertDetails({
        ...detail,
        ...Object.fromEntries(
          Object.entries(linkedReport).filter(([, value]) => value != null)
        ),
        alert_id: detail.id,
        detection_confidence:
          linkedReport.detection_confidence ?? detail.confidence,
        investigation_id: linkedInvestigation?.id ?? null,
        label: linkedReport.label ?? detail.attack_type,
        dataset: linkedReport.dataset ?? null,
        occurrence_count: linkedReport.occurrence_count ?? null,
        average_confidence: linkedReport.average_confidence ?? null,
      });

      if (linkedInvestigation) {
        // IMPORTANT:
        // Fetch the latest investigation from the backend.
        // Do not depend on potentially stale list data.
        const latestInvestigation = await request(
          `/investigations/${encodeURIComponent(linkedInvestigation.id)}`,
          {},
          token
        );

        const reportData = latestInvestigation.report_data ?? {};

        // The incident endpoint does not include every detector field.
        // Prefer the authoritative values from Member 2's investigation report.
        setAlertDetails((previous) => ({
          ...previous,
          label: reportData.label ?? previous?.label,
          dataset: reportData.dataset ?? previous?.dataset,
          investigation_id:
            reportData.investigation_id ?? previous?.investigation_id,
          detection_confidence:
            reportData.detection_confidence ?? previous?.detection_confidence,
          severity: reportData.severity ?? previous?.severity,
        }));

        setInvestigation({
          ...reportData,

          // Keep database metadata available to the dashboard.
          id: latestInvestigation.id,
          investigation_id:
            reportData.investigation_id ?? latestInvestigation.id,
          alert_id: reportData.alert_id ?? latestInvestigation.incident_id,
          report_data: reportData,

          // Prefer the report's generation timestamp.
          created_at:
            reportData.generated_at ??
            latestInvestigation.updated_at ??
            latestInvestigation.created_at,

          processing_status: latestInvestigation.processing_status,
          workflow_status: latestInvestigation.workflow_status,
        });

        setWorkflowChoice(
          latestInvestigation.workflow_status ?? "NEW"
        );
      }
    } catch (err) {
      setError(`Could not load alert details: ${err.message}`);
    } finally {
      setDetailLoading(false);
    }
  }

  // -------------------- SAVE WORKFLOW --------------------

  async function saveWorkflow() {
    if (investigation?.id == null || !workflowChoice) return;

    setSavingWorkflow(true);
    setError("");
    setMessage("");

    try {
      const updated = await request(
        `/investigations/${encodeURIComponent(investigation.id)}/workflow`,
        {
          method: "PATCH",
          body: JSON.stringify({
            workflow_status: workflowChoice,
          }),
        },
        token
      );

      setInvestigation((previous) => ({
        ...previous,
        ...updated,

        // Keep the report fields and metadata together.
        ...((updated.report_data ?? previous.report_data)
          ? updated.report_data ?? previous.report_data
          : {}),

        id: updated.id ?? previous.id,
        investigation_id:
          updated.id ?? previous.investigation_id,
        workflow_status: updated.workflow_status ?? workflowChoice,
      }));

      setMessage("Investigation workflow status updated.");

      await loadOverview();
    } catch (err) {
      setError(`Could not update workflow: ${err.message}`);
    } finally {
      setSavingWorkflow(false);
    }
  }

  // -------------------- RESPONSE ACTION REVIEW --------------------

  async function reviewResponseAction(actionId, decision) {
    const notes = window.prompt(
      `Enter review notes for ${decision.toLowerCase()} (optional):`,
      ""
    );

    // Cancel means the reviewer does not want to submit the decision.
    if (notes === null) return;

    setError("");
    setMessage("");

    try {
      await request(
        `/response-actions/${encodeURIComponent(actionId)}/approval`,
        {
          method: "POST",
          body: JSON.stringify({
            decision,
            notes,
          }),
        },
        token
      );

      setMessage(`Response action #${actionId} was ${decision.toLowerCase()}.`);
      await loadOverview();
    } catch (err) {
      setError(`Could not review response action: ${err.message}`);
    }
  }

  // -------------------- DATASET MANAGEMENT --------------------

  async function loadDatasets() {
    if (!token) return;
    setDatasetLoading(true);
    setDatasetError("");
    try {
      const data = await request("/api/v1/datasets/", {}, token);
      const rows = getRows(data);
      setDatasets(rows);
      // Restore the latest uploaded dataset after a browser refresh/login.
      // Preserve an explicitly selected dataset once the user has chosen one.
      setSelectedDataset((current) => current ?? rows[0] ?? null);
    } catch (err) {
      setDatasetError(`Could not load datasets: ${err.message}`);
    } finally {
      setDatasetLoading(false);
    }
  }

async function uploadDataset(event) {
  event.preventDefault();

  if (!datasetFile || !token) return;

  setDatasetBusy(true);
  setDatasetError("");
  setDatasetMessage("Uploading CSV and running Decision Tree classification...");

  try {
    const form = new FormData();
    form.append("file", datasetFile);

    const response = await fetch(`${API}/api/v1/datasets/upload`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
      },
      body: form,
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(
        typeof data.detail === "string"
          ? data.detail
          : `Upload failed (${response.status})`
      );
    }

    const uploadedDataset = data.dataset ?? data;

    const datasetForPrediction = {
      ...uploadedDataset,
      preview: data.preview ?? uploadedDataset.preview ?? [],
    };

    setSelectedDataset(datasetForPrediction);
    setDatasetFile(null);

    setDatasetMessage(
      "Dataset uploaded. Preparing complete dashboard results..."
    );

    // Reuse the prediction response generated during upload.
    // Fetch the complete CSV and calculate dashboard statistics.
    await runDatasetPrediction(
      data.prediction,
      datasetForPrediction
    );

    await loadDatasets();

  } catch (err) {
    setDatasetError(err.message);
  } finally {
    setDatasetBusy(false);
  }
}


  async function openDataset(datasetId) {
  setDatasetBusy(true);
  setDatasetError("");
  setDatasetMessage("");
  setDatasetPredictions([]);
  setDetectionData(null);

  try {
    const data = await request(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}`,
      {},
      token
    );

    const dataset = data.dataset ?? data;

    setSelectedDataset({
      ...dataset,
      preview: data.preview ?? dataset.preview ?? [],
    });

    // Load previously generated predictions, if available
    const predictionData = await request(
      `/api/v1/datasets/${encodeURIComponent(datasetId)}/predict`,
      { method: "POST" },
      token
    );

    // Reuse the same complete CSV parsing and grouped investigation flow as a new upload.
    await runDatasetPrediction(predictionData, {
      ...dataset,
      dataset_id: datasetId,
      preview: data.preview ?? dataset.preview ?? [],
    });
    setDatasetMessage("Dataset opened; full predictions and attack investigations loaded.");

  } catch (err) {
    setDatasetError(`Could not open dataset: ${err.message}`);
  } finally {
    setDatasetBusy(false);
  }
}
async function runDatasetPrediction(existingPrediction = null, dataset = selectedDataset) {
    if (!dataset?.dataset_id) return;
    setDatasetBusy(true);
    setDatasetError("");
    setDatasetMessage("");
    setDetectionData(null);
    setAttackInvestigations([]);
    try {
      const datasetId = encodeURIComponent(dataset.dataset_id);

      const data = existingPrediction ?? await request(
        `/api/v1/datasets/${datasetId}/predict`,
        { method: "POST" },
        token
      );
      setDatasetPredictions(array(data.predictions));

      // Classification is already available. Investigations are the more expensive second stage.
      setDatasetMessage("Decision Tree classification completed. Generating attack investigations...");
      try {
        const investigationData = await request(
          '/api/v1/datasets/' + datasetId + '/investigations',
          { method: 'POST' },
          token
        );
        setAttackInvestigations(array(investigationData.investigations));
        const savedDatasetAlerts = await request(
          `/api/v1/datasets/${datasetId}/alerts`,
          {},
          token
        );
        const savedRows = getRows(savedDatasetAlerts.alerts);
        await loadOverview();
        setAlerts(savedRows.map((item) => ({
          ...item,
          report_data: item.report_data ?? {},
        })));
        setDatasetMessage(
          `Classification complete (${data.predicted_rows ?? data.total_rows} rows). Generated ${investigationData.attack_type_count ?? array(investigationData.investigations).length} attack investigation report(s).`
        );
      } catch (investigationError) {
        setAttackInvestigations([]);
        setDatasetMessage('Classification completed. AI investigation unavailable: ' + investigationError.message);
      }

      // The POST response is only a short preview. Fetch the authenticated CSV
      // export to calculate counts from every predicted row, not just 20 rows.
      const csvResponse = await fetch(`${API}/api/v1/datasets/${datasetId}/predictions.csv`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!csvResponse.ok) {
        const errorData = await csvResponse.json().catch(() => ({}));
        throw new Error(errorData.detail || `Could not load complete prediction results (${csvResponse.status})`);
      }
      const fullRows = parseCsvText(await csvResponse.text());
      console.log("FIRST PREDICTION ROW:", fullRows[0]);
      console.log("ROW 79:", fullRows[78]);
      console.log("ANOMALY ROWS:", fullRows.filter(row =>
        String(row.is_anomaly).toLowerCase() === "true"
      ));
      if (!fullRows.length) throw new Error("The predictions CSV did not contain any result rows.");

      const normalCount = fullRows.filter(row => String(row.status ?? "").toLowerCase() === "normal").length;
      const attackCount = fullRows.filter(row => String(row.status ?? "").toLowerCase() === "attack").length;
      const distribution = {};
      fullRows.forEach(row => {
        const category = String(row.attack_type || row.prediction || "Unknown");
        distribution[category] = (distribution[category] || 0) + 1;
      });
      const confidenceValues = fullRows.map(row => Number(row.confidence)).filter(Number.isFinite);
      const averageConfidence = confidenceValues.length
        ? confidenceValues.reduce((sum, value) => sum + value, 0) / confidenceValues.length
        : null;

        // Autoencoder anomaly statistics from the complete prediction CSV
const anomalyRows = fullRows
  .map((row, index) => ({
    ...row,
    recordNumber: index + 1,
    anomalyScore: Number(row.anomaly_score),
    anomalyFlag:
      String(row.is_anomaly).toLowerCase() === "true",
  }))
  .filter(row => row.anomalyFlag);

const anomalyCount = anomalyRows.length;
const normalAnomalyCount = fullRows.length - anomalyCount;

const anomalyScores = fullRows
  .map(row => Number(row.anomaly_score))
  .filter(Number.isFinite);

const maxAnomalyScore = anomalyScores.length
  ? Math.max(...anomalyScores)
  : null;

const anomalyThreshold = 1.317503714561453;

      setDetectionData({
        datasetId: dataset.dataset_id,
        filename: dataset.filename,
        total: fullRows.length,
        normal: normalCount,
        attacks: attackCount,
        attackPercentage: fullRows.length ? (attackCount / fullRows.length) * 100 : 0,
        distribution: Object.entries(distribution).sort((a, b) => b[1] - a[1]),
        averageConfidence,
        confidenceRows: confidenceValues.length,
        autoencoderAvailable: data.models?.anomaly_detection === "Autoencoder",

        // Keep Autoencoder results separate from Decision Tree classifications.
        anomalyRows,
        anomalyCount,
        normalAnomalyCount,
        maxAnomalyScore,
        anomalyThreshold,

        rows: fullRows,
        generatedAt: new Date().toLocaleString(),
      });
      setDatasetMessage(`Decision Tree processed ${data.predicted_rows ?? fullRows.length} of ${data.total_rows ?? fullRows.length} rows. Phase 3 summary uses all ${fullRows.length} CSV result rows.`);
      await loadDatasets();
    } catch (err) {
      setDatasetError(`Prediction failed: ${err.message}`);
    } finally {
      setDatasetBusy(false);
    }
  }

  async function downloadPredictions() {
    if (!selectedDataset?.dataset_id) return;
    setDatasetBusy(true);
    setDatasetError("");
    try {
      const response = await fetch(
        `${API}/api/v1/datasets/${encodeURIComponent(selectedDataset.dataset_id)}/predictions.csv`,
        { headers: { Authorization: `Bearer ${token}` } }
      );
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `Download failed (${response.status})`);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${selectedDataset.filename?.replace(/\\.csv$/i, "") || "dataset"}_predictions.csv`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      setDatasetMessage("Prediction CSV downloaded.");
    } catch (err) {
      setDatasetError(`Could not download predictions: ${err.message}`);
    } finally {
      setDatasetBusy(false);
    }
  }


  // -------------------- PHASE 4 ANALYTICS --------------------

  async function loadDatasetComparisons() {
    setAnalyticsLoading(true);
    setAnalyticsMessage("");
    const summaries = [];
    try {
      for (const item of datasets) {
        if (!item.dataset_id) continue;
        try {
          const response = await fetch(
            `${API}/api/v1/datasets/${encodeURIComponent(item.dataset_id)}/predictions.csv`,
            { headers: { Authorization: `Bearer ${token}` } }
          );
          if (!response.ok) continue; // Dataset has not been predicted yet.
          const rows = parseCsvText(await response.text());
          if (!rows.length) continue;
          const attacks = rows.filter(row => String(row.status ?? "").toLowerCase() === "attack").length;
          const normal = rows.filter(row => String(row.status ?? "").toLowerCase() === "normal").length;
          summaries.push({
            dataset_id: item.dataset_id,
            filename: item.filename ?? "Dataset",
            total: rows.length,
            attacks,
            normal,
            attackRate: rows.length ? attacks / rows.length * 100 : 0,
          });
        } catch {
          // Keep other datasets available if one export cannot be read.
        }
      }
      setAnalyticsComparisons(summaries);
      setAnalyticsMessage(
        summaries.length
          ? `Loaded prediction summaries for ${summaries.length} dataset(s).`
          : "No saved prediction exports were found. Run predictions for additional datasets to compare them."
      );
    } finally {
      setAnalyticsLoading(false);
    }
  }

  function downloadAnalyticsReport() {
    if (!detectionData) return;
    const lines = [
      ["Metric", "Value"],
      ["Dataset", detectionData.filename],
      ["Total flows", detectionData.total],
      ["Normal traffic", detectionData.normal],
      ["Detected attacks", detectionData.attacks],
      ["Attack rate (%)", detectionData.attackPercentage.toFixed(2)],
      ["Average confidence (%)", detectionData.averageConfidence == null ? "" : (detectionData.averageConfidence * 100).toFixed(2)],
      ...detectionData.distribution.map(([name, count]) => [`Predicted class: ${name}`, count]),
    ];
    const csv = lines.map(row => row.map(value => `"${String(value ?? "").replace(/"/g, '""')}"`).join(",")).join("\\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${(detectionData.filename || "dataset").replace(/\\.csv$/i, "")}_analytics_report.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  // -------------------- PHASE 5: LIVE NETWORK MONITORING --------------------

  const refreshLiveStatus = useCallback(async () => {
    if (!token) return;
    try {
      const data = await request("/api/v1/live/status", {}, token);
      setLiveStatus(data);
      setLiveError(data.error ? `Capture error: ${data.error}` : "");
    } catch (err) {
      setLiveError(`Could not load live capture status: ${err.message}`);
    }
  }, [token]);

  async function startLiveCapture() {
    setLiveBusy(true);
    setLiveError("");
    setLiveMessage("");
    try {
      const data = await request("/api/v1/live/start", { method: "POST" }, token);
      setLiveMessage(data.message || "Live capture start requested.");
      await refreshLiveStatus();
    } catch (err) {
      setLiveError(`Could not start live capture: ${err.message}`);
      await refreshLiveStatus();
    } finally {
      setLiveBusy(false);
    }
  }

  async function stopLiveCapture() {
    setLiveBusy(true);
    setLiveError("");
    setLiveMessage("");
    try {
      const data = await request("/api/v1/live/stop", { method: "POST" }, token);
      setLiveMessage(data.message || "Live capture stop requested.");
      await refreshLiveStatus();
    } catch (err) {
      setLiveError(`Could not stop live capture: ${err.message}`);
      await refreshLiveStatus();
    } finally {
      setLiveBusy(false);
    }
  }

  // Refresh live counters and flow metadata while the dashboard is signed in.
  useEffect(() => {
    if (!token) return undefined;
    refreshLiveStatus();
    const timer = window.setInterval(refreshLiveStatus, 3000);
    return () => window.clearInterval(timer);
  }, [token, refreshLiveStatus]);

  // -------------------- LOGOUT --------------------

  function logout() {
    setToken("");
    setOverview(null);
    setAlerts([]);
    setInvestigations([]);
    setResponseActions([]);
    setAuditLogs([]);
    setSelectedAlertId(null);
    setAlertDetails(null);
    setInvestigation(null);
    setPassword("");
    setDatasets([]);
    setSelectedDataset(null);
    setDatasetPredictions([]);
    setDetectionData(null);
    setAttackInvestigations([]);
    setDetectionSearch("");
    setAnalyticsComparisons([]);
    setAnalyticsMessage("");
    setLiveStatus(null);
    setLiveError("");
    setLiveMessage("");
    setWorkflowChoice("NEW");
    setError("");
    setMessage("");
  }

  // -------------------- INITIAL DATA LOAD --------------------

  useEffect(() => {
    if (token) {
      loadOverview();
      loadDatasets();
    }
  }, [token, loadOverview]);

  // -------------------- LOGIN SCREEN --------------------

  if (!token) {
    return (
      <main className="soc">
        <section className="panel login-panel">
          <p className="eyebrow">
            THREAT INTELLIGENCE &amp; INVESTIGATION
          </p>

          <h1>AI-NIDS Security Center</h1>

          <p className="muted">
            Sign in to review security alerts and investigations.
          </p>

          {error && <p className="error">{error}</p>}
          {message && <p className="success-message">{message}</p>}

          <form onSubmit={login} className="login-form">
            <label htmlFor="username">Username</label>

            <input
              id="username"
              value={username}
              onChange={(event) => setUsername(event.target.value)}
              autoComplete="username"
              required
            />

            <label htmlFor="password">Password</label>

            <input
              id="password"
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="current-password"
              required
            />

            <button type="submit" disabled={loginLoading}>
              {loginLoading ? "Signing in..." : "Sign in"}
            </button>
          </form>
        </section>
      </main>
    );
  }

  // -------------------- REPORT DATA --------------------

  const overviewData = overview ?? {};
  const alert = alertDetails ?? {};
  const report = investigation ?? {};

  const iocs = array(report.iocs);
  const techniques = array(
    report.mitre_technique?.technique_id || report.mitre_technique?.technique_name
      ? [report.mitre_technique]
      : report.mitre_technique
  );
  const evidence = array(report.retrieved_evidence ?? report.evidence);
  const sources = array(report.sources);
  const uncertainties = array(report.uncertainties);
  const recommendations = array(report.recommendations);

  // Member 2's report does not currently provide separate observed_facts or
  // possible_explanations arrays. Build factual observations from its actual
  // IOC and MITRE fields; do not invent possible explanations.
  const facts = [
    ...iocs.map((ioc) => {
      const role = ioc?.role ? `${ioc.role} ` : "";
      const status = ioc?.status ? ` is classified as ${ioc.status}` : "";
      const reason = ioc?.reason ? ` (${ioc.reason})` : "";
      return `${role}${ioc?.type ?? "Indicator"} ${ioc?.value ?? ""}${status}${reason}`.trim();
    }),
    ...techniques.map((technique) =>
      `${technique?.technique_id ?? "MITRE technique"}: ${
        technique?.technique_name ?? technique?.name ?? "Technique name unavailable"
      } (${technique?.mapping_status ?? "mapping status unavailable"})`
    ),
  ];
  const explanations = array(report.possible_explanations);

  // -------------------- DASHBOARD FILTERS --------------------

  const filteredAlerts = alerts.filter((item) => {
    const query = alertSearch.trim().toLowerCase();
    const searchable = [
      item.alert_id, item.attack_type, item.source_ip, item.destination_ip,
      item.dataset, item.label, item.workflow_status, item.processing_status,
    ].map((value) => String(value ?? "")).join(" ").toLowerCase();
    const matchesSearch = !query || searchable.includes(query);
    const severity = String(item.severity ?? "unknown").toUpperCase();
    const matchesSeverity = severityFilter === "ALL" || severity === severityFilter;
    return matchesSearch && matchesSeverity;
  });

  // -------------------- DASHBOARD --------------------

  return (
    <main className="soc">
      <div className="soc-layout">
        <aside className="soc-sidebar">
          <div className="brand-lockup">
            <div className="brand-mark">N</div>
            <div><strong>AI-NIDS</strong><small>SECURITY CENTER</small></div>
          </div>
          <div className="sidebar-label">WORKSPACE</div>
          <nav className="soc-nav" aria-label="Dashboard navigation">
            <a className={activeSection === "overview" ? "active" : ""} href="#overview" onClick={() => setActiveSection("overview")}><span>▦</span> Overview</a>
            <a className={activeSection === "alerts" ? "active" : ""} href="#alerts" onClick={() => setActiveSection("alerts")}><span>◉</span> Security alerts</a>
            <a className={activeSection === "investigation" ? "active" : ""} href="#investigation" onClick={() => setActiveSection("investigation")}><span>⌕</span> Investigation</a>
            <a className={activeSection === "mitre" ? "active" : ""} href="#mitre" onClick={() => setActiveSection("mitre")}><span>◎</span> MITRE ATT&amp;CK</a>
            <a className={activeSection === "response" ? "active" : ""} href="#response" onClick={() => setActiveSection("response")}><span>⇄</span> Response center</a>
            <a className={activeSection === "audit" ? "active" : ""} href="#audit" onClick={() => setActiveSection("audit")}><span>▤</span> Audit history</a>
          </nav>
          <div className="sidebar-label">PLATFORM</div>
          <a className={activeSection === "dataset-manager" ? "active" : ""} href="#dataset-manager" onClick={() => setActiveSection("dataset-manager")}><span>▧</span> Dataset manager</a>
          <a className={activeSection === "threat-detection" ? "active" : ""} href="#threat-detection" onClick={() => setActiveSection("threat-detection")}><span>⌁</span> Threat detection</a>
          <a className={activeSection === "analytics" ? "active" : ""} href="#analytics" onClick={() => setActiveSection("analytics")}><span>▥</span> Analytics</a>
          <a className={activeSection === "live-monitoring" ? "active" : ""} href="#live-monitoring" onClick={() => setActiveSection("live-monitoring")}><span>◌</span> Live monitoring</a>
          <div className="sidebar-bottom">
            <div className="model-pill"><i></i><div><b>Decision Tree</b><small>Active detection model</small></div></div>
            <button className="sidebar-logout" onClick={logout}>↪ Sign out</button>
          </div>
        </aside>
        <div className="soc-main">
      <header className="topbar" id="overview">
        <div>
          <p className="eyebrow">SECURITY OPERATIONS CENTER</p>

          <h1>AI-NIDS Investigation Console</h1>

          <p className="muted">
            Detection · Threat intelligence · AI investigation · Review
          </p>
          <div className="model-status"><span className="status-dot" /> Active detection model: <strong>Decision Tree</strong></div>
        </div>

        <div className="toolbar">
          <button onClick={loadOverview} disabled={loading}>
            {loading ? "Refreshing..." : "Refresh"}
          </button>

          <button className="secondary" onClick={logout}>
            Logout
          </button>
        </div>
      </header>

      {error && <p className="error">{error}</p>}
      {message && <p className="success-message">{message}</p>}

      {/* -------------------- METRICS -------------------- */}

      <section className="metrics">
        <Metric
          label="Total alerts"
          value={overviewData.total_alerts}
        />

        <Metric
          label="High / critical"
          value={overviewData.high_critical_alerts}
        />

        <Metric
          label="Investigations"
          value={overviewData.total_investigations}
        />

        <Metric
          label="Completed investigations"
          value={overviewData.completed_investigations}
        />

        <Metric
          label="Awaiting review"
          value={overviewData.awaiting_review}
        />
      </section>

      {/* -------------------- DATASET MANAGEMENT -------------------- */}

      <section className="panel dataset-panel" id="dataset-manager">
        <div className="section-heading">
          <div>
            <p className="eyebrow">PHASE 2 · DATA PIPELINE</p>
            <h2>Dataset Manager</h2>
            <p className="muted">Upload CIC-IDS2017-compatible CSV files, inspect validation results, and run the active Decision Tree model.</p>
          </div>
          <span className="dataset-model-tag">Decision Tree · Active</span>
        </div>

        {datasetError && <p className="error">{datasetError}</p>}
        {datasetMessage && <p className="success-message">{datasetMessage}</p>}

        <form className="dataset-upload" onSubmit={uploadDataset}>
          <div>
            <label htmlFor="dataset-file">Choose CSV dataset</label>
            <input
              id="dataset-file"
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => setDatasetFile(event.target.files?.[0] ?? null)}
            />
            <small className="muted">Maximum file size: 25 MB. Prediction requires all 70 trained Decision Tree features.</small>
          </div>
          <button type="submit" disabled={!datasetFile || datasetBusy}>
            {datasetBusy ? "Please wait..." : "Upload dataset"}
          </button>
        </form>

        <div className="dataset-subheading">
          <h3>Uploaded datasets</h3>
          <button type="button" className="secondary" onClick={loadDatasets} disabled={datasetLoading || datasetBusy}>
            {datasetLoading ? "Refreshing..." : "Refresh list"}
          </button>
        </div>

        {datasets.length === 0 ? (
          <p className="muted">{datasetLoading ? "Loading datasets..." : "No uploaded datasets found yet."}</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>File</th><th>Rows</th><th>Columns</th><th>Prediction ready</th><th>Action</th></tr></thead>
              <tbody>
                {datasets.map((item) => (
                  <tr key={item.dataset_id}>
                    <td>{display(item.filename)}</td>
                    <td>{display(item.rows)}</td>
                    <td>{display(item.columns ?? item.cols)}</td>
                    <td><span className={`severity ${item.prediction_ready ? "low" : "high"}`}>{item.prediction_ready ? "Ready" : "Not ready"}</span></td>
                    <td><button type="button" className="secondary" onClick={() => openDataset(item.dataset_id)} disabled={datasetBusy}>View</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {selectedDataset && (
          <div className="dataset-details">
            <div className="dataset-subheading">
              <div><h3>Dataset details</h3><p className="muted">{display(selectedDataset.filename)} · ID: {display(selectedDataset.dataset_id)}</p></div>
              <span className={`severity ${selectedDataset.prediction_ready ? "low" : "high"}`}>{selectedDataset.prediction_ready ? "Prediction ready" : "Prediction not ready"}</span>
            </div>
            <div className="detail-grid dataset-stats">
              <Field label="Rows" value={selectedDataset.rows} />
              <Field label="Columns" value={selectedDataset.columns ?? selectedDataset.cols} />
              <Field label="Missing values" value={selectedDataset.missing_values} />
              <Field label="Duplicate rows" value={selectedDataset.duplicates ?? selectedDataset.duplicate_rows} />
              <Field label="Required features" value={selectedDataset.required_features} />
              <Field label="Available features" value={selectedDataset.available_features} />
            </div>
            {array(selectedDataset.missing_features).length > 0 && (
              <p className="error">Missing model features: {array(selectedDataset.missing_features).join(", ")}</p>
            )}
            {Array.isArray(selectedDataset.preview) && selectedDataset.preview.length > 0 && (
              <>
                <h3>Data preview (first {selectedDataset.preview.length} rows)</h3>
                <div className="table-wrap dataset-preview">
                  <table>
                    <thead><tr>{Object.keys(selectedDataset.preview[0]).slice(0, 8).map((key) => <th key={key}>{key}</th>)}</tr></thead>
                    <tbody>{selectedDataset.preview.slice(0, 8).map((row, index) => (
                      <tr key={index}>{Object.keys(selectedDataset.preview[0]).slice(0, 8).map((key) => <td key={key}>{display(row[key])}</td>)}</tr>
                    ))}</tbody>
                  </table>
                </div>
                <small className="muted">Showing up to 8 columns and 8 rows here. Full dataset remains on the server.</small>
              </>
            )}
            <div className="toolbar dataset-actions">
              <button type="button" onClick={runDatasetPrediction} disabled={!selectedDataset.prediction_ready || datasetBusy}>
                {datasetBusy ? "Processing..." : "Run Decision Tree prediction"}
              </button>
              <button type="button" className="secondary" onClick={downloadPredictions} disabled={!selectedDataset.prediction_ready || datasetBusy}>
                Download predictions CSV
              </button>
            </div>
            {datasetPredictions.length > 0 && (
              <>
                <h3>Prediction results (first {datasetPredictions.length} rows)</h3>
                <div className="table-wrap">
                  <table>
                    <thead><tr><th>Status</th><th>Prediction</th><th>Attack type</th><th>Confidence</th></tr></thead>
                    <tbody>{datasetPredictions.map((row, index) => (
                      <tr key={index}>
                        <td><span className={`severity ${String(row.status).toLowerCase() === "attack" ? "high" : "low"}`}>{display(row.status)}</span></td>
                        <td>{display(row.prediction)}</td>
                        <td>{display(row.attack_type)}</td>
                        <td>{confidence(row.confidence)}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                </div>
                <small className="muted">The API response displays a preview of prediction results. Download the CSV for the complete output.</small>
              </>
            )}
          </div>
        )}
      </section>

      {/* -------------------- PHASE 3 · THREAT DETECTION -------------------- */}
      <section className="panel phase3-panel" id="threat-detection">
        <div className="section-heading">
          <div>
            <p className="eyebrow">PHASE 3 · MODEL DETECTION</p>
            <h2>Threat Detection</h2>
            <p className="muted">Separate dataset-wide results for Decision Tree classification and Autoencoder anomaly detection, calculated from the complete predictions CSV returned by the backend.</p>
          </div>
          <span className="dataset-model-tag">Decision Tree · Active</span>
        </div>

        {!selectedDataset && <p className="muted">Open a prediction-ready dataset in Dataset Manager, then run Decision Tree prediction to populate this page.</p>}
        {selectedDataset && !selectedDataset.prediction_ready && <p className="error">This dataset is not compatible with the trained 70-feature Decision Tree model. No detection run is available.</p>}
        {selectedDataset?.prediction_ready && !detectionData && <p className="muted">Selected dataset: <strong>{display(selectedDataset.filename)}</strong>. Run prediction from Dataset Manager to load full detection results here.</p>}

        {detectionData && (
          <>
            <div className="phase3-run-meta">
              <span>Dataset: <strong>{display(detectionData.filename)}</strong></span>
              <span>Rows analyzed: <strong>{detectionData.total.toLocaleString()}</strong></span>
              <span>Updated: <strong>{detectionData.generatedAt}</strong></span>
            </div>
            <div className="phase3-kpis">
              <Metric label="Total flows analyzed" value={detectionData.total.toLocaleString()} />
              <Metric label="Normal traffic" value={detectionData.normal.toLocaleString()} />
              <Metric label="Detected attacks" value={detectionData.attacks.toLocaleString()} />
              <Metric label="Attack rate" value={`${detectionData.attackPercentage.toFixed(2)}%`} />
              <Metric label="Average confidence" value={detectionData.averageConfidence == null ? "—" : confidence(detectionData.averageConfidence)} />
            </div>

            <div className="phase3-grid">
              <div className="phase3-subpanel">
                <h3>Predicted attack distribution</h3>
                {detectionData.distribution.length === 0 ? <p className="muted">No prediction categories returned.</p> : detectionData.distribution.map(([name, count]) => (
                  <div className="phase3-bar-row" key={name}>
                    <div className="phase3-bar-label"><span>{name}</span><strong>{count.toLocaleString()}</strong></div>
                    <div className="phase3-track"><div className="phase3-fill" style={{ width: `${(count / detectionData.total) * 100}%` }} /></div>
                    <small className="muted">{((count / detectionData.total) * 100).toFixed(2)}% of rows</small>
                  </div>
                ))}
              </div>
              <div className="phase3-subpanel">
                <h3>Detection notes</h3>
                <ul className="phase3-notes">
                  <li>Decision Tree classifies flows as normal or attack and predicts an attack category.</li>
                  <li>Autoencoder independently flags unusual flows using reconstruction error.</li>
                  <li>An Autoencoder anomaly is a statistical deviation, not automatic confirmation of a cyberattack.</li>
                  <li>Summary and distribution use all {detectionData.total.toLocaleString()} prediction rows.</li>
                  <li>Confidence is the model's probability score, not a guarantee that a prediction is correct.</li>
                  <li>Source and destination IP fields are shown only if present in the uploaded CSV; the model does not invent them.</li>
                </ul>
                <button type="button" className="secondary" onClick={downloadPredictions} disabled={datasetBusy}>Download complete detection CSV</button>
              </div>
            </div>

            {/* -------------------- PER-ATTACK AI INVESTIGATIONS -------------------- */}
            <div className="phase3-subpanel" style={{ marginBottom: "22px" }}>
              <div className="section-heading">
                <div>
                  <p className="eyebrow">THREAT INTELLIGENCE · MITRE ATT&CK · RAG · OLLAMA</p>
                  <h3>AI-assisted attack alerts</h3>
                  <p className="muted">One report is generated for each distinct attack class found in this upload. BENIGN traffic is not displayed as an alert.</p>
                </div>
                <span className="dataset-model-tag">{attackInvestigations.length} attack type(s)</span>
              </div>
              {attackInvestigations.length === 0 ? (
                <p className="muted">No attack investigation reports are available. Run prediction again, or verify that attack rows were found and Member 2 dependencies are installed.</p>
              ) : attackInvestigations.map((item, index) => {
                const mitre = item.mitre_technique || {};
                const evidence = Array.isArray(item.evidence) ? item.evidence : [];
                const facts = Array.isArray(item.observed_facts) ? item.observed_facts : [];
                const uncertainties = Array.isArray(item.uncertainties) ? item.uncertainties : [];
                const recommendations = Array.isArray(item.recommendations) ? item.recommendations : [];
                return (
                  <article className="panel" key={item.investigation_id || item.alert_id || index}>
                    <div className="section-heading">
                      <div><p className="eyebrow">DETECTED ATTACK TYPE</p><h3>{display(item.attack_type)}</h3></div>
                      <span className={"severity " + String(item.severity || "medium").toLowerCase()}>{display(item.severity || "undetermined")} severity</span>
                    </div>
                    <div className="phase3-kpis">
                      <Metric label="Matching flows" value={Number(item.occurrence_count || 0).toLocaleString()} />
                      <Metric label="Average confidence" value={item.average_confidence == null ? "—" : confidence(item.average_confidence)} />
                      <Metric label="MITRE technique" value={mitre.technique_id || "Unmapped"} />
                    </div>
                    <p>{display(item.summary)}</p>
                    <p className="muted">{display(mitre.technique_name || "No candidate technique")} · {display(mitre.tactic || "Tactic not mapped")} · Mapping: {display(mitre.mapping_status || "unknown")}</p>
                    <p className="muted">RAG: {display(item.rag_status || "unknown")} · Ollama: {display(item.llm_status || "unknown")}</p>
                    {facts.length > 0 && <TextList title="Observed facts" items={facts} /> }
                    {evidence.length > 0 && (
                      <div className="text-list">
                        <h3>Retrieved RAG evidence</h3>
                        {evidence.map((source, sourceIndex) => <p key={sourceIndex}><strong>{display(source.source)}</strong>: {display(source.text)}</p>)}
                      </div>
                    )}
                    <TextList title="Recommended defensive actions" items={recommendations} />
                    {uncertainties.length > 0 && <TextList title="Uncertainties" items={uncertainties} /> }
                  </article>
                );
              })}
            </div>
            {detectionData.autoencoderAvailable ? (
              <>
            {/* -------------------- AUTOENCODER ANOMALY DETECTION -------------------- */}
            <div className="phase3-subpanel" style={{ marginBottom: "22px" }}>
              <div className="section-heading">
                <div>
                  <p className="eyebrow">UNSUPERVISED ANOMALY DETECTION</p>
                  <h3>Autoencoder Results</h3>
                  <p className="muted">
                    The Autoencoder evaluates reconstruction error independently of the Decision Tree.
                    An anomaly means the flow differs from patterns learned from benign traffic; it is
                    not, by itself, proof of a confirmed attack.
                  </p>
                </div>
                <span className="dataset-model-tag">Autoencoder · Anomaly detector</span>
              </div>

              <div className="phase3-kpis">
                <Metric label="Anomalies flagged" value={detectionData.anomalyCount.toLocaleString()} />
                <Metric label="Non-anomalous flows" value={detectionData.normalAnomalyCount.toLocaleString()} />
                <Metric
                  label="Anomaly rate"
                  value={`${detectionData.total ? (detectionData.anomalyCount / detectionData.total * 100).toFixed(2) : "0.00"}%`}
                />
                <Metric
                  label="Highest anomaly score"
                  value={detectionData.maxAnomalyScore == null ? "—" : detectionData.maxAnomalyScore.toFixed(6)}
                />
                <Metric label="Anomaly threshold" value={detectionData.anomalyThreshold.toFixed(6)} />
              </div>

              <p className="muted">
                A record is flagged when its reconstruction error exceeds the configured threshold.
                Current threshold: {detectionData.anomalyThreshold.toFixed(6)}.
              </p>

              <h3>Flagged anomaly records</h3>
              {detectionData.anomalyRows.length === 0 ? (
                <p className="muted">The Autoencoder did not flag any anomalies in this dataset.</p>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Row</th>
                        <th>Anomaly status</th>
                        <th>Anomaly score</th>
                        <th>Threshold</th>
                        <th>Decision Tree result</th>
                        <th>Destination Port</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detectionData.anomalyRows.slice(0, 100).map((row) => (
                        <tr key={`${detectionData.datasetId}-anomaly-${row.recordNumber}`}>
                          <td>{row.recordNumber}</td>
                          <td><span className="severity high">Anomaly</span></td>
                          <td>{Number.isFinite(row.anomalyScore) ? row.anomalyScore.toFixed(6) : "Not available"}</td>
                          <td>{detectionData.anomalyThreshold.toFixed(6)}</td>
                          <td>
                             {display(row.prediction || row.status || row.attack_type)}
                          </td>
                          <td>{display(row["Destination Port"] ?? row.destination_port)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {detectionData.anomalyRows.length > 100 && (
                <small className="muted">
                  Showing the first 100 of {detectionData.anomalyRows.length.toLocaleString()} flagged anomalies.
                  Download the complete predictions CSV for all records.
                </small>
              )}
            </div>


              </>
            ) : (
              <div className="phase3-subpanel" style={{ marginBottom: "22px" }}>
                <h3>Autoencoder Results</h3>
                <p className="muted">Autoencoder inference is not included in this repository branch. No anomaly count or threshold is being reported. Multiclass Decision Tree predictions and per-attack AI investigations above remain available.</p>
              </div>
            )}
            <div className="dataset-subheading phase3-results-heading">
              <div><h3>Decision Tree classification results</h3><p className="muted">Showing up to 100 rows from the complete backend export ({detectionData.total.toLocaleString()} total).</p></div>
              <input type="search" placeholder="Filter status or attack type" aria-label="Filter detection results" value={detectionSearch} onChange={event => setDetectionSearch(event.target.value)} />
            </div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Row</th><th>Status</th><th>Predicted class</th><th>Attack type</th><th>Confidence</th><th>Destination Port</th></tr></thead>
                <tbody>
                  {detectionData.rows.filter(row => `${row.status ?? ""} ${row.prediction ?? ""} ${row.attack_type ?? ""}`.toLowerCase().includes(detectionSearch.trim().toLowerCase())).slice(0, 100).map((row, index) => (
                    <tr key={`${detectionData.datasetId}-${index}`}>
                      <td>{index + 1}</td>
                      <td><span className={`severity ${String(row.status).toLowerCase() === "attack" ? "high" : "low"}`}>{display(row.status)}</span></td>
                      <td>{display(row.prediction)}</td>
                      <td>{display(row.attack_type)}</td>
                      <td>{confidence(row.confidence)}</td>
                      <td>{display(row["Destination Port"] ?? row.destination_port)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>


      {/* -------------------- PHASE 4 ANALYTICS -------------------- */}

      <section className="panel phase4-panel" id="analytics">
        <div className="section-heading">
          <div>
            <p className="eyebrow">PHASE 4 · SECURITY ANALYTICS</p>
            <h2>Analytics Dashboard</h2>
            <p className="muted">Dataset-wide analytics calculated from complete Decision Tree prediction exports.</p>
          </div>
          <span className="dataset-model-tag">Decision Tree · Active</span>
        </div>

        {!detectionData ? (
          <p className="muted">Run prediction for a dataset in Dataset Manager to view its analytics here.</p>
        ) : (
          <>
            <div className="phase3-run-meta">
              <span>Dataset: <strong>{display(detectionData.filename)}</strong></span>
              <span>Flows: <strong>{detectionData.total.toLocaleString()}</strong></span>
              <span>Analysis generated: <strong>{detectionData.generatedAt}</strong></span>
            </div>

            <div className="phase4-kpis">
              <Metric label="Total network flows" value={detectionData.total.toLocaleString()} />
              <Metric label="Normal traffic" value={detectionData.normal.toLocaleString()} />
              <Metric label="Malicious traffic" value={detectionData.attacks.toLocaleString()} />
              <Metric label="Malicious traffic rate" value={`${detectionData.attackPercentage.toFixed(2)}%`} />
            </div>

            <div className="phase4-grid">
              <div className="phase3-subpanel">
                <h3>Normal vs malicious traffic</h3>
                {[
                  ["Normal", detectionData.normal],
                  ["Attack", detectionData.attacks],
                ].map(([label, count]) => (
                  <div className="phase3-bar-row" key={label}>
                    <div className="phase3-bar-label"><span>{label}</span><strong>{Number(count).toLocaleString()}</strong></div>
                    <div className="phase3-track"><div className={`phase3-fill ${label === "Attack" ? "phase4-attack-fill" : ""}`} style={{ width: `${detectionData.total ? Number(count) / detectionData.total * 100 : 0}%` }} /></div>
                    <small className="muted">{detectionData.total ? (Number(count) / detectionData.total * 100).toFixed(2) : "0.00"}% of flows</small>
                  </div>
                ))}
              </div>

              <div className="phase3-subpanel">
                <h3>Predicted class breakdown</h3>
                {detectionData.distribution.map(([name, count]) => (
                  <div className="phase3-bar-row" key={name}>
                    <div className="phase3-bar-label"><span>{name}</span><strong>{Number(count).toLocaleString()}</strong></div>
                    <div className="phase3-track"><div className="phase3-fill" style={{ width: `${detectionData.total ? Number(count) / detectionData.total * 100 : 0}%` }} /></div>
                    <small className="muted">{detectionData.total ? (Number(count) / detectionData.total * 100).toFixed(2) : "0.00"}% of flows</small>
                  </div>
                ))}
              </div>
            </div>

            <div className="phase3-subpanel phase4-benchmark">
              <h3>Decision Tree model benchmark</h3>
              <p className="muted">Previously measured binary-classification results on the full CIC-IDS2017 held-out test set. These are benchmark metrics, not metrics calculated from the currently selected upload.</p>
              <div className="phase4-benchmark-grid">
                <Metric label="Accuracy" value="96.27%" />
                <Metric label="Precision" value="95.11%" />
                <Metric label="Recall" value="85.47%" />
                <Metric label="F1-score" value="90.02%" />
              </div>
            </div>

            <div className="dataset-subheading phase4-actions">
              <div><h3>Dataset comparison</h3><p className="muted">Compare datasets that already have saved prediction CSV exports.</p></div>
              <button type="button" className="secondary" onClick={loadDatasetComparisons} disabled={analyticsLoading}>
                {analyticsLoading ? "Comparing..." : "Compare predicted datasets"}
              </button>
            </div>
            {analyticsMessage && <p className="muted">{analyticsMessage}</p>}
            {analyticsComparisons.length > 0 && (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Dataset</th><th>Flows</th><th>Normal</th><th>Attacks</th><th>Attack rate</th></tr></thead>
                  <tbody>
                    {analyticsComparisons.map(item => (
                      <tr key={item.dataset_id}>
                        <td>{display(item.filename)}</td>
                        <td>{item.total.toLocaleString()}</td>
                        <td>{item.normal.toLocaleString()}</td>
                        <td>{item.attacks.toLocaleString()}</td>
                        <td>{item.attackRate.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="phase4-actions">
              <button type="button" onClick={downloadAnalyticsReport}>Download analytics report (CSV)</button>
            </div>
          </>
        )}
      </section>

      {/* -------------------- PHASE 5: LIVE NETWORK MONITORING -------------------- */}

      <section className="panel live-monitoring-panel" id="live-monitoring">
        <div className="section-heading">
          <div>
            <p className="eyebrow">PHASE 5 · REAL-TIME NETWORK CAPTURE</p>
            <h2>Live Network Monitoring</h2>
            <p className="muted">Captures packet metadata from this computer's Wi-Fi interface. Packet payloads are not stored.</p>
          </div>
          <span className={`severity ${liveStatus?.running ? "low" : "medium"}`}>
            {liveStatus?.running ? "CAPTURING" : "STOPPED"}
          </span>
        </div>

        {liveError && <p className="error">{liveError}</p>}
        {liveMessage && <p className="success-message">{liveMessage}</p>}

        <div className="live-toolbar">
          <div>
            <span className="muted">Network interface</span>
            <strong>{display(liveStatus?.interface)}</strong>
          </div>
          <div className="toolbar">
            <button type="button" onClick={startLiveCapture} disabled={liveBusy || Boolean(liveStatus?.running)}>
              {liveBusy ? "Please wait..." : "Start capture"}
            </button>
            <button type="button" className="secondary" onClick={stopLiveCapture} disabled={liveBusy || !liveStatus?.running}>
              Stop capture
            </button>
            <button type="button" className="secondary" onClick={refreshLiveStatus} disabled={liveBusy}>
              Refresh
            </button>
          </div>
        </div>

        <div className="live-kpis">
          <Metric label="Captured packets" value={(liveStatus?.packet_count ?? 0).toLocaleString()} />
          <Metric label="Total bytes" value={(liveStatus?.total_bytes ?? 0).toLocaleString()} />
          <Metric label="Observed flows" value={(liveStatus?.flow_count ?? 0).toLocaleString()} />
          <Metric label="Capture status" value={liveStatus?.running ? "Running" : "Stopped"} />
        </div>

        <div className="live-notice">
          <strong>Decision Tree prediction: disabled for live traffic.</strong>
          <p className="muted">The current capture collects packet and flow metadata only. It does not generate the 70 validated CIC-IDS2017 model features, so these live flows are not sent to the Decision Tree.</p>
        </div>

        <div className="dataset-subheading">
          <div>
            <h3>Recent observed flows</h3>
            <p className="muted">Latest flow records returned by the capture service. Status refreshes every 3 seconds.</p>
          </div>
          <span className="muted">{Array.isArray(liveStatus?.flows) ? liveStatus.flows.length : 0} shown</span>
        </div>

        {!liveStatus?.flows?.length ? (
          <p className="muted">No flow records yet. Start capture and generate normal network activity to see metadata here.</p>
        ) : (
          <div className="table-wrap live-flow-table">
            <table>
              <thead>
                <tr>
                  <th>Source IP</th><th>Source port</th><th>Destination IP</th>
                  <th>Destination port</th><th>Protocol</th><th>Packets</th>
                  <th>Bytes</th><th>Duration (s)</th><th>Last seen</th>
                </tr>
              </thead>
              <tbody>
                {liveStatus.flows.slice().reverse().map((flow, index) => (
                  <tr key={`${flow.source_ip}-${flow.source_port}-${flow.destination_ip}-${flow.destination_port}-${flow.protocol}-${index}`}>
                    <td>{display(flow.source_ip)}</td>
                    <td>{display(flow.source_port)}</td>
                    <td>{display(flow.destination_ip)}</td>
                    <td>{display(flow.destination_port)}</td>
                    <td>{display(flow.protocol)}</td>
                    <td>{Number(flow.packets ?? 0).toLocaleString()}</td>
                    <td>{Number(flow.bytes ?? 0).toLocaleString()}</td>
                    <td>{display(flow.duration_seconds)}</td>
                    <td>{flow.last_seen ? new Date(flow.last_seen).toLocaleTimeString() : "Not available"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* -------------------- RESPONSE ACTION REVIEW -------------------- */}

      <section className="panel response-review-panel" id="response">
        <div className="section-heading">
          <div>
            <h2>Response Action Review</h2>
            <p className="muted">
              Review recommendations and record an administrator decision.
              No network action is executed by approving or rejecting here.
            </p>
          </div>
          <strong>{responseActions.length} response actions</strong>
        </div>

        {responseActions.length === 0 ? (
          <p className="muted">
            No response recommendations yet. Upload and classify a dataset, or create an incident, to generate recommendations for administrator review.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Action ID</th>
                  <th>Incident</th>
                  <th>Attack / Severity</th>
                  <th>Recommendation</th>
                  <th>Priority</th>
                  <th>Approval</th>
                  <th>Execution</th>
                  <th>Notes</th>
                  <th>Review</th>
                </tr>
              </thead>
              <tbody>
                {responseActions.map((action) => (
                  <tr key={action.id}>
                    <td>#{action.id}</td>
                    <td>#{action.incident_id}</td>
                    <td>
                      <strong>{display(action.attack_type)}</strong>
                      <div className="muted">
                        {display(action.severity)} · {display(action.source_ip)}
                      </div>
                    </td>
                    <td>
                      {action.recommended_action === "INVESTIGATE_AND_REQUEST_ADMIN_REVIEW"
                        ? "Investigate and request administrator review"
                        : action.recommended_action === "ISOLATION_REQUIRES_ADMIN_APPROVAL"
                          ? "Consider host isolation (administrator approval required)"
                          : action.recommended_action === "INVESTIGATE_AND_MONITOR"
                            ? "Investigate and monitor"
                            : action.recommended_action === "LOG_AND_MONITOR"
                              ? "Log and monitor"
                              : display(action.recommended_action)}
                    </td>
                    <td>{display(action.priority)}</td>
                    <td>
                      <span
                        className={`severity ${String(
                          action.approval_status ?? "unknown"
                        ).toLowerCase()}`}
                      >
                        {display(action.approval_status)}
                      </span>
                    </td>
                    <td>{display(action.execution_status)}</td>
                    <td>
                      {display(action.notes)}
                      {action.reviewed_by && (
                        <div className="muted">
                          Reviewed by {display(action.reviewed_by)}
                          {action.reviewed_at ? " · " + new Date(action.reviewed_at).toLocaleString() : ""}
                        </div>
                      )}
                    </td>
                    <td>
                      {action.approval_status === "PENDING" ? (
                        <div className="toolbar">
                          <button
                            type="button"
                            onClick={() =>
                              reviewResponseAction(action.id, "APPROVED")
                            }
                          >
                            Approve
                          </button>
                          <button
                            type="button"
                            className="secondary"
                            onClick={() =>
                              reviewResponseAction(action.id, "REJECTED")
                            }
                          >
                            Reject
                          </button>
                        </div>
                      ) : (
                        <span className="muted">Reviewed</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>


      {/* -------------------- AUDIT HISTORY -------------------- */}

      <section className="panel audit-history-panel" id="audit">
        <div className="section-heading">
          <div>
            <h2>Audit History</h2>
            <p className="muted">
              Administrator decisions recorded for response actions.
            </p>
          </div>
          <strong>{auditLogs.length} audit records</strong>
        </div>

        {auditLogs.length === 0 ? (
          <p className="muted">
            No audit records found yet. New administrator approvals and
            rejections will appear here.
          </p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Audit ID</th>
                  <th>Action ID</th>
                  <th>Incident</th>
                  <th>Administrator</th>
                  <th>Decision</th>
                  <th>Notes</th>
                  <th>Reviewed At</th>
                </tr>
              </thead>
              <tbody>
                {auditLogs.map((log) => (
                  <tr key={log.id}>
                    <td>#{log.id}</td>
                    <td>#{log.response_action_id}</td>
                    <td>#{log.incident_id}</td>
                    <td>{display(log.admin_username)}</td>
                    <td>
                      <span
                        className={`severity ${String(
                          log.decision ?? "unknown"
                        ).toLowerCase()}`}
                      >
                        {display(log.decision)}
                      </span>
                    </td>
                    <td>{display(log.notes)}</td>
                    <td>
                      {log.reviewed_at
                        ? new Date(log.reviewed_at).toLocaleString()
                        : "Not available"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

            {/* -------------------- WORKSPACE -------------------- */}

      <section className="workspace" id="alerts">
        <aside className="panel alert-panel">
          <div className="section-heading">
            <div>
              <h2>Security alerts</h2>

              <p className="muted">
                Showing {filteredAlerts.length} of {alerts.length} alerts
              </p>
            </div>
          </div>

          <div className="alert-filters">
            <input
              type="search"
              aria-label="Search alerts"
              placeholder="Search ID, attack, IP, dataset..."
              value={alertSearch}
              onChange={(event) => setAlertSearch(event.target.value)}
            />
            <select
              aria-label="Filter by severity"
              value={severityFilter}
              onChange={(event) => setSeverityFilter(event.target.value)}
            >
              <option value="ALL">All severities</option>
              <option value="CRITICAL">Critical</option>
              <option value="HIGH">High</option>
              <option value="MEDIUM">Medium</option>
              <option value="LOW">Low</option>
            </select>
          </div>

          {loading && alerts.length === 0 && (
            <p>Loading alerts...</p>
          )}

          {!loading && alerts.length === 0 && (
            <p className="muted">
              No alerts returned by the backend.
            </p>
          )}
          {alerts.length > 0 && filteredAlerts.length === 0 && (
            <p className="muted">No alerts match your search or severity filter.</p>
          )}
          <div className="alert-list">
            {filteredAlerts.map((item) => (
              <button
                key={item.alert_id}
                className={`alert-row ${
                  Number(selectedAlertId) === Number(item.alert_id)
                    ? "selected"
                    : ""
                }`}
                onClick={() => selectAlert(item)}
              >
                <div className="row-between">
                  <strong>Alert #{item.alert_id}</strong>

                  <span
                    className={`severity ${String(
                      item.severity ?? "unknown"
                    ).toLowerCase()}`}
                  >
                    {display(item.severity)}
                  </span>
                </div>

                <span>{display(item.attack_type)}</span>

                <span className="muted">
                  {display(item.source_ip)} →{" "}
                  {display(item.destination_ip)}
                </span>

                <span className="muted">
                  Dataset: {display(item.dataset ?? item.report_data?.dataset)} · Confidence:{" "}
                  {confidence(item.detection_confidence ?? item.confidence)}
                </span>
                {item.occurrence_count != null && (
                  <span className="muted">
                    Detected flows: {Number(item.occurrence_count).toLocaleString()}
                  </span>
                )}

                <span className="muted">
                  Workflow: {display(item.workflow_status)} · Report:{" "}
                  {display(item.processing_status)}
                </span>
              </button>
            ))}
          </div>

          {overviewData.alerts_by_attack_type && (
            <section className="attack-summary">
              <h3>Alerts by attack type</h3>

              {Object.entries(
                overviewData.alerts_by_attack_type
              ).length === 0 ? (
                <p className="muted">
                  No attack categories available.
                </p>
              ) : (
                <ul>
                  {Object.entries(
                    overviewData.alerts_by_attack_type
                  ).map(([name, count]) => (
                    <li key={name}>
                      <span>{name}</span>
                      <strong>{count}</strong>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          )}
        </aside>

        {/* -------------------- DETAIL COLUMN -------------------- */}

        <section className="detail-column" id="investigation">
          {!selectedAlertId && (
            <section className="panel empty-state">
              <h2>Investigation workspace</h2>

              <p className="muted">
                Select an alert to view its details and linked
                investigation report.
              </p>
            </section>
          )}

          {detailLoading && (
            <section className="panel">
              Loading alert and investigation details...
            </section>
          )}

          {selectedAlertId && !detailLoading && alertDetails && (
            <>
              {/* -------------------- ALERT DETAILS -------------------- */}

              <section className="panel">
                <h2>Alert details</h2>

                <div className="detail-grid">
                  <Field label="Alert ID" value={alert.alert_id} />

                  <Field
                    label="Investigation ID"
                    value={alert.investigation_id}
                  />

                  <Field label="Created at" value={alert.created_at} />

                  <Field label="Source IP" value={alert.source_ip} />

                  <Field
                    label="Destination IP"
                    value={alert.destination_ip}
                  />

                  <Field
                    label="Attack type"
                    value={alert.attack_type}
                  />

                  <Field label="Dataset" value={alert.dataset} />

                  <Field
                    label="Detection confidence"
                    value={confidence(alert.detection_confidence)}
                  />

                  <Field label="Detection label" value={alert.label} />

                  <Field label="Severity" value={alert.severity} />

                  <Field
                    label="Incident status"
                    value={alert.status}
                  />
                </div>
              </section>

              {/* -------------------- NO INVESTIGATION -------------------- */}

              {!investigation && (
                <section className="panel">
                  <h2>Investigation report</h2>

                  <p className="muted">
                    No investigation report is linked to this alert yet.
                  </p>
                </section>
              )}

              {/* -------------------- INVESTIGATION REPORT -------------------- */}

              {investigation && (
                <>
                  <section className="panel">
                    <h2>AI investigation summary</h2>

                    <p>{display(report.summary)}</p>

                    <div className="detail-grid">
                      <Field
                        label="Investigation ID"
                        value={report.investigation_id}
                      />

                      <Field
                        label="Report created"
                        value={report.created_at}
                      />

                      <Field
                        label="Report status"
                        value={report.processing_status}
                      />

                      <Field
                        label="Attack type"
                        value={alert.attack_type}
                      />

                      <Field
                        label="Label"
                        value={alert.label}
                      />

                      <Field
                        label="Severity"
                        value={alert.severity}
                      />

                      <Field
                        label="Dataset"
                        value={alert.dataset}
                      />

                      <Field
                        label="Confidence"
                        value={confidence(alert.detection_confidence)}
                      />

                      <Field
                        label="Analysis type"
                        value={report.analysis_type}
                      />
                    </div>

                    {report.analysis_type ===
                      "RULE_BASED_PRELIMINARY" && (
                      <p className="muted">
                        This report uses rule-based preliminary analysis.
                        It is not an AI-generated or independently
                        verified threat assessment.
                      </p>
                    )}
                  </section>

                  {/* -------------------- IOC EXTRACTION -------------------- */}

                  <section className="panel">
                    <h2>IOC extraction &amp; enrichment</h2>

                    <p className="muted">
                      Extracted indicators and threat-intelligence context
                    </p>

                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Type</th>
                            <th>Value</th>
                            <th>Enrichment</th>
                          </tr>
                        </thead>

                        <tbody>
                          {iocs.map((ioc, index) => (
                            <tr
                              key={`${ioc?.value ?? "ioc"}-${index}`}
                            >
                              <td>{display(ioc?.type)}</td>
                              <td>{display(ioc?.value)}</td>

                              <td>
                                <div>
                                  <strong>{display(ioc?.status)}</strong>
                                  {ioc?.source && <div className="muted">Source: {ioc.source}</div>}
                                  {ioc?.reason && <div className="muted">{ioc.reason}</div>}
                                  {!ioc?.status && !ioc?.source && !ioc?.reason && (
                                    <pre>{display(ioc?.enrichment ?? ioc?.threat_intelligence)}</pre>
                                  )}
                                </div>
                              </td>
                            </tr>
                          ))}

                          {iocs.length === 0 && (
                            <tr>
                              <td colSpan="3">
                                No IOC data returned.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  </section>

                  {/* -------------------- MITRE ATT&CK -------------------- */}

                  <section className="panel" id="mitre">
                    <h2>MITRE ATT&amp;CK mapping</h2>

                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Technique ID</th>
                            <th>Technique</th>
                            <th>Candidate status</th>
                          </tr>
                        </thead>

                        <tbody>
                          {techniques.map((technique, index) => (
                            <tr
                              key={`${
                                technique?.technique_id ?? "technique"
                              }-${index}`}
                            >
                              <td>
                                {display(technique?.technique_id)}
                              </td>

                              <td>
                                {display(
                                  technique?.technique_name ?? technique?.name
                                )}
                              </td>

                              <td>
                                {display(
                                  technique?.mapping_status ?? technique?.candidate_status
                                )}
                              </td>
                            </tr>
                          ))}

                          {techniques.length === 0 && (
                            <tr>
                              <td colSpan="3">
                                No technique mappings returned.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  </section>

                  {/* -------------------- INVESTIGATION REASONING -------------------- */}

                  <section className="panel">
                    <h2>Investigation reasoning</h2>

                    <TextList
                      title="Observed facts"
                      items={facts}
                    />

                    {explanations.length > 0 && (
                      <TextList
                        title="Possible explanations"
                        items={explanations}
                      />
                    )}

                    <TextList
                      title="Uncertainties and limitations"
                      items={uncertainties}
                    />
                  </section>

                  {/* -------------------- EVIDENCE -------------------- */}

                  <section className="panel">
                    <h2>Investigation evidence</h2>

                    <p className="muted">
                      Retrieved knowledge-base passages and supporting context
                      used during the AI investigation.
                    </p>

                    {evidence.length === 0 && (
                      <p className="muted">
                        No evidence returned.
                      </p>
                    )}

                    {evidence.map((item, index) => (
                      <article
                        className="evidence-card"
                        key={index}
                      >
                        <div className="row-between">
                          <strong>
                            {display(
                              item?.document_source ??
                                item?.source ??
                                "Evidence source"
                            )}
                          </strong>

                          <span className="muted">
                            {(item?.similarity ?? item?.similarity_score) == null
                              ? ""
                              : `Similarity: ${Number(
                                  item.similarity ?? item.similarity_score
                                ).toFixed(3)}`}
                          </span>
                        </div>

                        <p>
                          {typeof (item?.text ?? item?.retrieved_text ?? item?.detail) === "object" &&
                          (item?.text ?? item?.retrieved_text ?? item?.detail) !== null
                            ? JSON.stringify(
                                item.text ?? item.retrieved_text ?? item.detail,
                                null,
                                2
                              )
                            : display(
                                item?.text ?? item?.retrieved_text ?? item?.detail
                              )}
                        </p>
                      </article>
                    ))}

                    <TextList
                      title="Report sources"
                      items={sources}
                    />
                  </section>

                  {/* -------------------- RECOMMENDATIONS -------------------- */}

                  <section className="panel">
                    <h2>Defensive recommendations</h2>

                    <TextList
                      title="Recommended actions"
                      items={recommendations}
                    />

                    <p className="muted">
                      Recommendations require human review. Displaying
                      them does not execute a network action.
                    </p>
                  </section>

                  {/* -------------------- WORKFLOW -------------------- */}

                  <section className="panel">
                    <h2>Investigation workflow</h2>

                    <div className="detail-grid">
                      <Field
                        label="Processing status"
                        value={report.processing_status}
                      />

                      <Field
                        label="Human workflow status"
                        value={report.workflow_status}
                      />
                    </div>

                    <label htmlFor="workflow-status">
                      Update workflow status
                    </label>

                    <div className="toolbar workflow-controls">
                      <select
                        id="workflow-status"
                        value={workflowChoice}
                        onChange={(event) =>
                          setWorkflowChoice(event.target.value)
                        }
                      >
                        <option value="NEW">New</option>
                        <option value="IN_REVIEW">In review</option>
                        <option value="REVIEWED">Reviewed</option>
                        <option value="RESOLVED">Resolved</option>
                      </select>

                      <button
                        onClick={saveWorkflow}
                        disabled={
                          savingWorkflow ||
                          !workflowChoice ||
                          investigation.id == null
                        }
                      >
                        {savingWorkflow ? "Saving..." : "Save status"}
                      </button>
                    </div>
                  </section>

                  {/* -------------------- RAW REPORT -------------------- */}

                  <section className="panel">
                    <h2>Report details</h2>

                    <p className="muted">
                      Investigation report data returned by the backend
                    </p>

                    <pre className="report-json">
                      {JSON.stringify(report, null, 2)}
                    </pre>
                  </section>
                </>
              )}
            </>
          )}
        </section>
      </section>

      <footer>
        AI-NIDS Response System · Investigation findings are
        evidence-based assessments, not guaranteed conclusions.
      </footer>
        </div>
      </div>
    </main>
  );
}

// -------------------- REUSABLE COMPONENTS --------------------

function Metric({ label, value }) {
  return (
    <article className="metric-card">
      <span className="muted">{label}</span>
      <strong>{value == null ? "—" : value}</strong>
    </article>
  );
}

function Field({ label, value }) {
  return (
    <div className="field">
      <span className="muted">{label}</span>
      <strong>{display(value)}</strong>
    </div>
  );
}

function TextList({ title, items }) {
  return (
    <div className="text-list">
      <h3>{title}</h3>

      {items.length === 0 ? (
        <p className="muted">No data returned.</p>
      ) : (
        <ul>
          {items.map((item, index) => (
            <li key={index}>
              {typeof item === "object" && item !== null ? (
                <pre>{JSON.stringify(item, null, 2)}</pre>
              ) : (
                display(item)
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default App;
