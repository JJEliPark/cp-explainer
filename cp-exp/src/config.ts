import axios from "axios";

export const API_BASE_URL = process.env.REACT_APP_API_URL || "";

function getOrCreateSessionId(): string {
  const key = "cp_explainer_session_id";
  try {
    const existing = window.sessionStorage.getItem(key);
    if (existing) return existing;
    const generated =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
    window.sessionStorage.setItem(key, generated);
    return generated;
  } catch {
    return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
  }
}

export const SESSION_ID = getOrCreateSessionId();
axios.defaults.headers.common["X-Session-Id"] = SESSION_ID;
