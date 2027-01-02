/* TruthLens AI — Manifest V3 Popup Controller (XSS-Safe) */
const API_BASE = "https://truthlens-ai-w9qx.onrender.com";

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeUrl(u) {
  const s = String(u || "").trim();
  return s.startsWith("https://") || s.startsWith("http://") ? s : "";
}

function setVisible(id, show) {
  document.getElementById(id).classList.toggle("hidden", !show);
}

function showError(msg) {
  const el = document.getElementById("error-box");
  el.textContent = msg;
  setVisible("error-box", true);
}

async function checkBackend() {
  const dot = document.getElementById("backend-status");
  try {
    const r = await fetch(`${API_BASE}/api/health`);
    if (r.ok) {
      dot.textContent = "API Online";
      dot.style.background = "rgba(34, 197, 94, 0.35)";
      return true;
    }
  } catch {}
  dot.textContent = "API Offline";
  dot.style.background = "rgba(239, 68, 68, 0.4)";
  return false;
}

async function extractFromActiveTab(mode) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) throw new Error("No active browser tab found.");
  if (tab.url && !tab.url.startsWith("http://") && !tab.url.startsWith("https://")) {
    throw new Error("TruthLens AI can only analyze standard http/https web pages.");
  }
  await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
  const results = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: (m) => window.__truthLensExtract(m),
    args: [mode],
  });
  return results?.[0]?.result;
}

function renderReport(data, extractedImageUrl) {
  setVisible("result-card", true);
  const verdict = document.getElementById("res-verdict");
  verdict.textContent = data.prediction || "—";

  const lang = data.detected_language?.language || data.routed_language || "en";
  document.getElementById("res-lang").textContent = lang.toUpperCase();

  const pct = (Number(data.confidence || 0) * 100).toFixed(1);
  const bar = document.getElementById("res-bar");
  bar.style.width = `${pct}%`;
  const lower = String(data.prediction || "").toLowerCase();
  if (data.is_uncertain) bar.style.background = "#d97706";
  else if (lower.includes("fake") || lower.includes("misleading") || lower.includes("false")) bar.style.background = "#dc2626";
  else bar.style.background = "#16a34a";

  document.getElementById("res-meta").textContent = `${pct}% calibrated confidence · ${data.model_name}`;

  // LIME chips
  const chipsEl = document.getElementById("xai-chips");
  const limeFeats = data.explanation?.lime?.features || [];
  chipsEl.innerHTML = limeFeats.slice(0, 6).map((f) => {
    const cls = f.weight > 0 ? "chip-risk" : "chip-safe";
    const sign = f.weight > 0 ? "+" : "";
    return `<span class="chip ${cls}">${escapeHtml(f.word)} (${sign}${Number(f.weight).toFixed(2)})</span>`;
  }).join("");
  document.getElementById("xai-summary").textContent = data.explanation?.summary || "";

  // Fact-check evidence
  const fc = data.fact_check;
  document.getElementById("fc-cat").textContent = fc?.evidence_category || "Insufficient evidence";
  const fcItems = document.getElementById("fc-items");
  if (fc?.evidence?.length) {
    fcItems.innerHTML = fc.evidence.slice(0, 3).map((ev) => {
      const u = safeUrl(ev.source_url);
      return `<div class="ev-item">
        <strong>${escapeHtml(ev.source_name)}</strong>: ${escapeHtml(ev.source_verdict)}
        ${u ? ` · <a href="${u}" target="_blank" rel="noopener noreferrer">Source ↗</a>` : ""}
      </div>`;
    }).join("");
  } else {
    fcItems.innerHTML = `<div class="muted" style="margin-top:4px;">${escapeHtml(fc?.message || "No matching fact-check found.")}</div>`;
  }

  // Detected lead image URL (handy for Phase 4/6 image check!)
  const imgBox = document.getElementById("img-url-box");
  if (extractedImageUrl) {
    const safeImg = safeUrl(extractedImageUrl);
    if (safeImg) {
      imgBox.innerHTML = `<strong>Lead Image Detected:</strong> <a href="${API_BASE}/pages/image-check.html" target="_blank" rel="noopener noreferrer">Open Image Verifier ↗</a><br/><span class="muted">${escapeHtml(safeImg.slice(0, 110))}</span>`;
      setVisible("img-url-box", true);
    } else {
      setVisible("img-url-box", false);
    }
  } else {
    setVisible("img-url-box", false);
  }
}

async function runMode(mode) {
  setVisible("error-box", false);
  setVisible("result-card", false);
  setVisible("loading-box", true);
  try {
    const extracted = await extractFromActiveTab(mode);
    if (!extracted || (!extracted.text && !extracted.title)) {
      throw new Error(mode === "selection" ? "Select some news text on the page first!" : "Could not extract text from this page.");
    }
    const payloadText = (extracted.text || extracted.title).trim();
    if (payloadText.length < 10) {
      throw new Error("Please select at least 10 characters to analyze.");
    }
    const resp = await fetch(`${API_BASE}/api/extension/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: mode === "selection" ? "" : extracted.title,
        text: payloadText,
        page_url: extracted.page_url,
        language: "auto",
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `API error (${resp.status})`);
    renderReport(data, mode === "headline" ? extracted.image_url : "");
  } catch (err) {
    showError(err.message || "Failed to connect to TruthLens AI backend. Is uvicorn running?");
  } finally {
    setVisible("loading-box", false);
  }
}

document.addEventListener("DOMContentLoaded", () => {
  checkBackend();
  document.getElementById("btn-selection").addEventListener("click", () => runMode("selection"));
  document.getElementById("btn-page").addEventListener("click", () => runMode("page"));
  document.getElementById("btn-headline").addEventListener("click", () => runMode("headline"));
});
