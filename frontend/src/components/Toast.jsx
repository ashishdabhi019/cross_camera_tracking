import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, Info, X, XCircle } from 'lucide-react';

const ToastContext = createContext(null);

const DEFAULTS = {
  success: { duration: 7000, title: 'Changes saved', Icon: CheckCircle2 },
  info: { duration: 7000, title: 'Notice', Icon: Info },
  warning: { duration: 10000, title: 'Warning', Icon: AlertTriangle },
  error: { duration: 12000, title: 'Action Failed', Icon: XCircle },
};

export function ToastProvider({ children }) {
  const [items, setItems] = useState([]);
  const pausedIdsRef = useRef(new Set());
  const rmTimersRef = useRef({});

  const dismiss = useCallback((id) => {
    pausedIdsRef.current.delete(id);
    setItems((prev) => prev.map((t) => (t.id === id ? { ...t, exiting: true } : t)));
    if (rmTimersRef.current[id]) clearTimeout(rmTimersRef.current[id]);
    rmTimersRef.current[id] = setTimeout(() => {
      delete rmTimersRef.current[id];
      setItems((prev) => prev.filter((t) => t.id !== id));
    }, 280);
  }, []);

  useEffect(() => () => {
    Object.values(rmTimersRef.current).forEach(clearTimeout);
  }, []);

  const hasActiveCountdown = items.some((t) => t.duration > 0 && !t.stopped && !t.exiting);

  useEffect(() => {
    if (!hasActiveCountdown) return undefined;
    const stepMs = 100;
    const iv = setInterval(() => {
      const toDismiss = [];
      setItems((prev) => prev.map((t) => {
        if (t.exiting || t.stopped || t.duration <= 0 || pausedIdsRef.current.has(t.id)) {
          return t;
        }
        const nextRem = Math.max(0, t.remainingMs - stepMs);
        if (nextRem <= 0) toDismiss.push(t.id);
        return { ...t, remainingMs: nextRem };
      }));
      toDismiss.forEach((id) => dismiss(id));
    }, stepMs);
    return () => clearInterval(iv);
  }, [hasActiveCountdown, dismiss]);

  const toggleExpand = useCallback((id) => {
    setItems((prev) => prev.map((t) => (t.id === id ? { ...t, expanded: !t.expanded } : t)));
  }, []);

  const stopAutoClose = useCallback((id) => {
    setItems((prev) => prev.map((t) => (t.id === id ? { ...t, stopped: true } : t)));
  }, []);

  const push = useCallback((opts) => {
    const type = DEFAULTS[opts?.type] ? opts.type : 'info';
    const meta = DEFAULTS[type];
    const message = String(opts?.message || opts?.description || '').trim();
    const title = String(opts?.title || meta.title).trim();
    const duration = opts?.duration !== undefined ? opts.duration : meta.duration;
    const id = `toast_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

    setItems((prev) => {
      const deduped = prev.filter((t) => !(t.type === type && t.message === message && t.title === title));
      return [
        ...deduped.slice(-3),
        {
          id,
          type,
          title,
          message,
          duration,
          remainingMs: duration,
          expanded: type === 'error' || type === 'warning',
          stopped: duration <= 0,
          exiting: false,
        },
      ];
    });
    return id;
  }, []);

  const api = useMemo(() => ({
    push,
    dismiss,
    success: (message, title = 'Success', duration) => push({ type: 'success', message, title, duration }),
    info: (message, title = 'Update', duration) => push({ type: 'info', message, title, duration }),
    warning: (message, title = 'Warning', duration) => push({ type: 'warning', message, title, duration }),
    error: (message, title = 'Action Failed', duration) => push({ type: 'error', message, title, duration }),
  }), [push, dismiss]);

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className="toast-viewport" role="region" aria-label="Notifications" aria-live="polite">
        {items.map((t) => {
          const { Icon } = DEFAULTS[t.type];
          const secsLeft = Math.max(1, Math.ceil((t.remainingMs || 0) / 1000));
          const progressPct = t.duration > 0 ? Math.max(0, Math.min(100, (t.remainingMs / t.duration) * 100)) : 0;
          return (
            <div
              key={t.id}
              className={`toast-card toast-${t.type} ${t.exiting ? 'exiting' : ''}`}
              role={t.type === 'error' || t.type === 'warning' ? 'alert' : 'status'}
              onMouseEnter={() => { pausedIdsRef.current.add(t.id); }}
              onMouseLeave={() => { pausedIdsRef.current.delete(t.id); }}
            >
              <div className="toast-head">
                <span className="toast-status-icon" aria-hidden="true">
                  <Icon size={20} strokeWidth={2} />
                </span>
                <div className="toast-title">{t.title}</div>
                <div className="toast-actions">
                  {t.message && (
                    <button
                      type="button"
                      className="toast-icon-btn"
                      onClick={() => toggleExpand(t.id)}
                      aria-label={t.expanded ? 'Collapse details' : 'Expand details'}
                      title={t.expanded ? 'Hide details' : 'Show details'}
                    >
                      {t.expanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                    </button>
                  )}
                  <button
                    type="button"
                    className="toast-icon-btn"
                    onClick={() => dismiss(t.id)}
                    aria-label="Dismiss notification"
                    title="Close"
                  >
                    <X size={15} />
                  </button>
                </div>
              </div>

              {t.expanded && t.message && (
                <div className="toast-expand">
                  <div className="toast-msg">{t.message}</div>
                  <div style={{ marginTop: 10 }}>
                    <button type="button" className="btn btn-sm toast-okay-btn" onClick={() => dismiss(t.id)}>
                      Okay
                    </button>
                  </div>
                </div>
              )}

              {!t.stopped && t.duration > 0 && (
                <div className="toast-countdown-bar">
                  <span>
                    This message will close in <strong>{secsLeft}</strong> {secsLeft === 1 ? 'second' : 'seconds'}.{' '}
                    <button type="button" className="toast-stop-btn" onClick={() => stopAutoClose(t.id)}>
                      Click to stop.
                    </button>
                  </span>
                  <div className="toast-progress-track">
                    <div className="toast-progress-fill" style={{ width: `${progressPct}%` }} />
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    return {
      push: () => '',
      dismiss: () => {},
      success: () => '',
      info: () => '',
      warning: () => '',
      error: () => '',
    };
  }
  return ctx;
}
