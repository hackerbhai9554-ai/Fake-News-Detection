/* =====================================================================
   TruthLens AI — Shared Frontend API Client & Safe Rendering Utilities
   Connects strictly to the live FastAPI backend (same-origin by default).
   ===================================================================== */

const TruthLens = (() => {
  const TOKEN_KEY = "truthlens_jwt";
  const USER_KEY = "truthlens_user";

  // Same-origin works when served by FastAPI (`http://127.0.0.1:8000`).
  // Fallback for opening HTML directly from a static server on another port.
  const API_BASE =
    window.location.protocol === "file:" || window.location.port === "5500"
      ? "http://127.0.0.1:8000"
      : "";

  function getToken() {
    try { return localStorage.getItem(TOKEN_KEY); } catch { return null; }
  }

  function getUser() {
    try {
      const raw = localStorage.getItem(USER_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch { return null; }
  }

  function setSession(token, user) {
    localStorage.setItem(TOKEN_KEY, token);
    localStorage.setItem(USER_KEY, JSON.stringify(user));
  }

  function clearSession() {
    localStorage.removeItem(TOKEN_KEY);
    localStorage.removeItem(USER_KEY);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function safeHttpUrl(url) {
    const s = String(url || "").trim();
    if (s.startsWith("https://") || s.startsWith("http://")) return s;
    return "";
  }

  function verdictBadgeClass(prediction, isUncertain) {
    if (isUncertain) return "badge-amber";
    const p = String(prediction || "").toLowerCase();
    if (p.includes("fake") || p.includes("misleading") || p.includes("false")) return "badge-red";
    if (p.includes("real") || p.includes("true") || p.includes("reliable")) return "badge-green";
    return "badge-blue";
  }

  async function apiFetch(path, options = {}) {
    const headers = Object.assign({}, options.headers || {});
    const token = getToken();
    if (token) headers["Authorization"] = `Bearer ${token}`;
    if (options.body && !(options.body instanceof FormData) && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }

    const resp = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers,
    });

    let data = null;
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      data = await resp.json();
    } else {
      data = { detail: await resp.text() };
    }

    if (!resp.ok) {
      const msg = data?.detail || `Request failed (${resp.status})`;
      const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
      err.status = resp.status;
      throw err;
    }
    return data;
  }

  async function logout(redirectTo = "/") {
    try {
      if (getToken()) {
        await apiFetch("/api/auth/logout", { method: "POST" });
      }
    } catch {
      // Clear local session even if server already expired token
    } finally {
      clearSession();
      window.location.href = redirectTo;
    }
  }

  function hydrateNavbar() {
    const actionsEl = document.getElementById("nav-auth-actions");
    if (!actionsEl) return;
    const user = getUser();
    const isSubpage = window.location.pathname.includes("/pages/");
    const prefix = isSubpage ? "" : "pages/";

    if (user && getToken()) {
      actionsEl.innerHTML = `
        <a href="${prefix}dashboard.html" class="btn btn-outline btn-sm">${escapeHtml(user.full_name.split(" ")[0])}</a>
        <button id="logout-btn" class="btn btn-primary btn-sm" type="button">Log out</button>
      `;
      const btn = document.getElementById("logout-btn");
      if (btn) btn.addEventListener("click", () => logout(isSubpage ? "../index.html" : "index.html"));
    } else {
      actionsEl.innerHTML = `
        <a href="${prefix}login.html" class="btn btn-outline btn-sm">Sign In</a>
        <a href="${prefix}signup.html" class="btn btn-primary btn-sm">Sign Up</a>
      `;
    }
  }

  function requireAuth(loginUrl = "login.html") {
    if (!getToken()) {
      window.location.href = loginUrl;
      return false;
    }
    return true;
  }

  function formatDate(iso) {
    if (!iso) return "—";
    try {
      return new Date(iso).toLocaleString("en-IN", {
        day: "2-digit", month: "short", year: "numeric",
        hour: "2-digit", minute: "2-digit",
      });
    } catch { return String(iso); }
  }

  document.addEventListener("DOMContentLoaded", hydrateNavbar);

  return {
    API_BASE,
    getToken,
    getUser,
    setSession,
    clearSession,
    escapeHtml,
    safeHttpUrl,
    verdictBadgeClass,
    apiFetch,
    logout,
    requireAuth,
    formatDate,
  };
})();
