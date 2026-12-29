const NOTIFIED_STORAGE_KEY = "sp_browser_notified_ids";
const seenIdsMemory = new Set();

function loadSeenIds() {
  try {
    const raw = window.sessionStorage.getItem(NOTIFIED_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        parsed.forEach((id) => seenIdsMemory.add(id));
      }
    }
  } catch {
    // Ignore storage errors in restricted contexts
  }
  return seenIdsMemory;
}

function markIdSeen(id) {
  if (!id) return;
  seenIdsMemory.add(id);
  try {
    const recent = Array.from(seenIdsMemory).slice(-100);
    window.sessionStorage.setItem(NOTIFIED_STORAGE_KEY, JSON.stringify(recent));
  } catch {
    // Ignore storage errors
  }
}

export function isBrowserNotificationSupported() {
  return typeof window !== "undefined" && "Notification" in window;
}

export function getBrowserNotificationPermission() {
  if (!isBrowserNotificationSupported()) return "unsupported";
  return window.Notification.permission || "default";
}

export async function requestBrowserNotificationPermission() {
  if (!isBrowserNotificationSupported()) return "unsupported";
  if (window.Notification.permission === "granted") return "granted";
  try {
    return await window.Notification.requestPermission();
  } catch {
    return window.Notification.permission || "denied";
  }
}

export function sendBrowserNotification({ id, title, body, onClick } = {}) {
  if (!isBrowserNotificationSupported()) return null;
  if (window.Notification.permission !== "granted") return null;
  const seen = loadSeenIds();
  if (id && seen.has(id)) return null;

  try {
    const notif = new window.Notification(title || "SalesPilot AI", {
      body: body || "",
      tag: id || undefined,
    });
    if (id) markIdSeen(id);
    if (typeof onClick === "function") {
      notif.onclick = () => {
        try {
          window.focus?.();
        } catch {
          // Ignore focus errors
        }
        onClick();
        notif.close?.();
      };
    }
    return notif;
  } catch {
    return null;
  }
}
