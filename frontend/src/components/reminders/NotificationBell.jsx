import React, { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bell, BellRing, CheckCheck, ExternalLink, Send } from "lucide-react";
import { reminderService } from "@/services/reminderService";
import { useAuth } from "@/context/AuthContext";
import { useToast } from "@/context/ToastContext";
import { Skeleton } from "@/components/ui/skeleton";
import {
  getBrowserNotificationPermission,
  requestBrowserNotificationPermission,
  sendBrowserNotification,
} from "@/utils/browserNotifications";

function resolveEntityRoute(entityType, entityId) {
  if (!entityType || !entityId) return "/reminders";
  switch (String(entityType).toUpperCase()) {
    case "PROPOSAL":
    case "QUOTATION":
      return `/proposals/${encodeURIComponent(entityId)}`;
    case "DEAL":
      return `/leads/${encodeURIComponent(entityId)}`;
    default:
      return "/reminders";
  }
}

export function NotificationBell() {
  const { user } = useAuth();
  const { addToast } = useToast();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [open, setOpen] = useState(false);
  const [composeOpen, setComposeOpen] = useState(false);
  const [recipientId, setRecipientId] = useState("");
  const [msgTitle, setMsgTitle] = useState("");
  const [msgBody, setMsgBody] = useState("");
  const [notifPermission, setNotifPermission] = useState(() =>
    getBrowserNotificationPermission(),
  );
  const containerRef = useRef(null);

  const { data, isLoading } = useQuery({
    queryKey: ["notifications", "bell"],
    queryFn: () => reminderService.listNotifications({ limit: 10 }),
    enabled: Boolean(user),
    refetchInterval: 30000,
  });

  const { data: teammates = [] } = useQuery({
    queryKey: ["notifications", "teammates"],
    queryFn: () => reminderService.listTeammates(),
    enabled: Boolean(user) && composeOpen,
  });

  useEffect(() => {
    if (!open) return;
    const onOutside = (e) => {
      if (containerRef.current && !containerRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onOutside);
    return () => document.removeEventListener("mousedown", onOutside);
  }, [open]);

  const markReadMutation = useMutation({
    mutationFn: (id) => reminderService.markNotificationRead(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["notifications"] });
    },
  });

  const markAllMutation = useMutation({
    mutationFn: () => reminderService.markAllNotificationsRead(),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["notifications"] });
    },
  });

  const sendMutation = useMutation({
    mutationFn: (payload) => reminderService.sendNotification(payload),
    onSuccess: () => {
      setMsgTitle("");
      setMsgBody("");
      setRecipientId("");
      setComposeOpen(false);
      queryClient.invalidateQueries({ queryKey: ["notifications"] });
      addToast("Notification sent to teammate.");
    },
    onError: (err) => {
      addToast(err?.message || "Unable to send notification", "error");
    },
  });

  const items = useMemo(() => data?.items || [], [data]);
  const unreadCount = data?.unread_count || 0;

  useEffect(() => {
    if (notifPermission !== "granted" || !items.length) return;
    for (const item of items) {
      if (!item.is_read) {
        sendBrowserNotification({
          id: item.id,
          title: item.title,
          body: item.body,
          onClick: () =>
            navigate(
              resolveEntityRoute(
                item.related_entity_type,
                item.related_entity_id,
              ),
            ),
        });
      }
    }
  }, [items, notifPermission, navigate]);

  const handleRequestPermission = async () => {
    const perm = await requestBrowserNotificationPermission();
    setNotifPermission(perm);
    if (perm === "granted") {
      addToast("Browser notifications enabled.");
    }
  };

  const handleToggleBell = () => {
    const next = !open;
    setOpen(next);
    if (next && notifPermission === "default") {
      requestBrowserNotificationPermission().then(setNotifPermission);
    }
  };

  const handleSendTeammate = (e) => {
    e.preventDefault();
    if (!recipientId || !msgTitle.trim() || !msgBody.trim()) return;
    sendMutation.mutate({
      recipient_user_id: recipientId,
      title: msgTitle.trim(),
      body: msgBody.trim(),
    });
  };

  const handleNotificationClick = (item) => {
    if (!item.is_read) {
      markReadMutation.mutate(item.id);
    }
    setOpen(false);
    navigate(
      resolveEntityRoute(item.related_entity_type, item.related_entity_id),
    );
  };

  return (
    <div className="relative" ref={containerRef}>
      <button
        type="button"
        onClick={handleToggleBell}
        aria-label="Open notifications"
        className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 text-slate-600 transition-colors hover:bg-slate-100 hover:text-slate-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-900"
        title="Notifications"
      >
        <Bell className="h-4 w-4" />
        {unreadCount > 0 && (
          <span
            data-testid="notification-unread-badge"
            className="absolute -right-1 -top-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-rose-600 px-1 text-[10px] font-bold text-white"
          >
            {unreadCount > 99 ? "99+" : unreadCount}
          </span>
        )}
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Notifications dropdown"
          className="absolute right-0 mt-2 w-80 sm:w-96 rounded-xl border border-slate-200 bg-white shadow-xl dark:border-slate-800 dark:bg-slate-950 z-50 overflow-hidden"
        >
          <div className="flex items-center justify-between border-b border-slate-100 dark:border-slate-800 px-3.5 py-2.5">
            <span className="text-xs font-semibold text-slate-900 dark:text-white">
              Notifications ({unreadCount} unread)
            </span>
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => setComposeOpen((prev) => !prev)}
                aria-label="Notify teammate"
                className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
              >
                <Send className="h-3 w-3" />
                {composeOpen ? "Close" : "Notify"}
              </button>
              {unreadCount > 0 && (
                <button
                  type="button"
                  onClick={() => markAllMutation.mutate()}
                  disabled={markAllMutation.isPending}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
                >
                  <CheckCheck className="h-3.5 w-3.5" />
                  Mark all read
                </button>
              )}
            </div>
          </div>

          {notifPermission === "default" && (
            <div className="flex items-center justify-between gap-2 border-b border-slate-100 dark:border-slate-800 bg-indigo-50/60 dark:bg-indigo-950/30 px-3.5 py-2">
              <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-700 dark:text-slate-300">
                <BellRing className="h-3.5 w-3.5 text-indigo-600 dark:text-indigo-400" />
                Get desktop alerts for reminders
              </span>
              <button
                type="button"
                onClick={handleRequestPermission}
                className="rounded bg-indigo-600 px-2 py-0.5 text-[11px] font-semibold text-white hover:bg-indigo-700"
              >
                Enable
              </button>
            </div>
          )}

          {composeOpen && (
            <form
              onSubmit={handleSendTeammate}
              className="space-y-2 border-b border-slate-100 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-900/50 p-3 text-xs"
            >
              <select
                aria-label="Select teammate"
                value={recipientId}
                onChange={(e) => setRecipientId(e.target.value)}
                required
                className="h-8 w-full rounded-md border border-slate-200 bg-white px-2.5 text-xs text-slate-900 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-100"
              >
                <option value="">Select teammate...</option>
                {teammates.map((tm) => (
                  <option key={tm.id} value={tm.id}>
                    {tm.full_name} ({tm.role})
                  </option>
                ))}
              </select>
              <input
                type="text"
                aria-label="Notification title"
                placeholder="Notification title..."
                maxLength={200}
                value={msgTitle}
                onChange={(e) => setMsgTitle(e.target.value)}
                required
                className="h-8 w-full rounded-md border border-slate-200 bg-white px-2.5 text-xs text-slate-900 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-100"
              />
              <textarea
                rows={2}
                aria-label="Notification message"
                placeholder="Write a message for your teammate..."
                maxLength={2000}
                value={msgBody}
                onChange={(e) => setMsgBody(e.target.value)}
                required
                className="w-full rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-900 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-100"
              />
              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={sendMutation.isPending}
                  className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
                >
                  <Send className="h-3 w-3" />
                  {sendMutation.isPending ? "Sending..." : "Send"}
                </button>
              </div>
            </form>
          )}

          <div className="max-h-80 overflow-y-auto divide-y divide-slate-100 dark:divide-slate-800/80">
            {isLoading ? (
              <div className="p-3 space-y-2">
                <Skeleton className="h-12 w-full" />
                <Skeleton className="h-12 w-full" />
              </div>
            ) : items.length === 0 ? (
              <div className="p-6 text-center text-xs text-slate-500">
                You are all caught up. No reminder notifications yet.
              </div>
            ) : (
              items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNotificationClick(item)}
                  className={`flex w-full items-start justify-between gap-2 px-3.5 py-2.5 text-left transition-colors hover:bg-slate-50 dark:hover:bg-slate-900/60 ${
                    !item.is_read ? "bg-indigo-50/40 dark:bg-indigo-950/20" : ""
                  }`}
                >
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center gap-1.5">
                      {!item.is_read && (
                        <span className="h-2 w-2 shrink-0 rounded-full bg-indigo-600" />
                      )}
                      <span className="truncate text-xs font-semibold text-slate-900 dark:text-slate-100">
                        {item.title}
                      </span>
                    </div>
                    <p className="line-clamp-2 text-[11px] text-slate-500 dark:text-slate-400">
                      {item.body}
                    </p>
                  </div>
                  <ExternalLink className="h-3.5 w-3.5 shrink-0 text-slate-400 mt-0.5" />
                </button>
              ))
            )}
          </div>

          <div className="border-t border-slate-100 dark:border-slate-800 bg-slate-50/60 dark:bg-slate-900/40 px-3.5 py-2 text-right">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                navigate("/reminders");
              }}
              className="text-[11px] font-medium text-indigo-600 hover:underline dark:text-indigo-400"
            >
              Open Reminders Center →
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default NotificationBell;
