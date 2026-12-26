import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle, BarChart3, Check, ChevronDown, Clock, Cpu, Film,
  GitCompareArrows, LayoutDashboard, LayoutGrid, Menu, Moon, PanelLeftClose,
  Pencil, PenTool, RefreshCw, Sun, Users, X,
} from 'lucide-react';
import { LuVideo } from 'react-icons/lu';
import {
  AnalyticsView, HistoryView, IdentitiesView, MismatchesView,
  OverviewView, SystemView, TransitionsView,
} from './components/AnalysisViews.jsx';
import { AnnotateAndTrainView } from './components/AnnotateAndTrainView.jsx';
import { ToastProvider, useToast } from './components/Toast.jsx';
import { GalleryView, LiveMonitoringView, VideoViewerView } from './components/VideoAndLiveViews.jsx';

const LiveNavIcon = ({ size }) => <LuVideo size={size} />;

const SECTIONS = [
  { id: 'overview', group: 'Workspace', label: 'Overview', icon: LayoutDashboard },
  { id: 'live', group: 'Workspace', label: 'Live Camera Monitoring', icon: LiveNavIcon },
  { id: 'annotate', group: 'Workspace', label: 'Annotate & Retrain', icon: PenTool },
  { id: 'identities', group: 'Identity Tracking', label: 'Global Person Identities', icon: Users },
  { id: 'transitions', group: 'Identity Tracking', label: 'Cross-Camera History', icon: GitCompareArrows },
  { id: 'gallery', group: 'Identity Tracking', label: 'Detection Gallery', icon: LayoutGrid },
  { id: 'videos', group: 'Identity Tracking', label: 'Annotated Video Viewer', icon: Film },
  { id: 'mismatches', group: 'Identity Tracking', label: 'Identity Mismatch Analysis', icon: AlertTriangle },
  { id: 'analytics', group: 'Evaluation & System', label: 'Analytics', icon: BarChart3 },
  { id: 'history', group: 'Evaluation & System', label: 'Local History', icon: Clock },
  { id: 'system', group: 'Evaluation & System', label: 'System Performance', icon: Cpu },
];

function RunSelector({ runs, value, onChange, loading }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onPointerDown = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  const activeRun = runs.find((r) => r.name === value);
  const formatSize = (mb) => (mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${Math.round(mb || 0)} MB`);

  return (
    <div className="run-picker" ref={wrapRef}>
      <button
        type="button"
        className={`run-trigger ${open ? 'open' : ''}`}
        onClick={() => setOpen((o) => !o)}
        disabled={!runs.length && loading}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label="Select pipeline run"
      >
        <span className={`run-dot ${loading ? 'loading' : ''}`} />
        <span className="run-label-muted">Run</span>
        <span className="run-name">{value || 'Loading...'}</span>
        {activeRun && <span className="run-pill">{activeRun.n_identities} GIDs</span>}
        <ChevronDown size={14} className="run-chevron" />
      </button>

      {open && (
        <div className="run-popover" role="listbox" aria-label="Saved pipeline runs">
          <div className="run-popover-head">
            <span>Pipeline Runs</span>
            <span>{runs.length} saved</span>
          </div>
          {runs.map((r) => {
            const isSelected = r.name === value;
            return (
              <button
                key={r.name}
                type="button"
                role="option"
                aria-selected={isSelected}
                className={`run-option ${isSelected ? 'active' : ''}`}
                onClick={() => {
                  onChange(r.name);
                  setOpen(false);
                }}
              >
                <div className="run-option-main">
                  <div className="run-option-top">
                    <span>{r.name}</span>
                    {r.has_metrics && <span className="badge badge-good">Evaluated</span>}
                  </div>
                  <div className="run-option-meta">
                    {r.n_identities} GIDs · {r.n_identities_multi_camera} multi-cam · {r.n_tracklets} tracklets · {formatSize(r.disk_mb)}
                  </div>
                </div>
                {isSelected && <Check size={15} strokeWidth={2.2} />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function initialsFromName(name) {
  const parts = String(name || '').trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return 'OP';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

function SidebarFooterCard({ toast, collapsed, onExpand }) {
  const [profile, setProfile] = useState(() => {
    try {
      const raw = localStorage.getItem('opticid_operator_profile_v2');
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && parsed.name) {
          return { name: String(parsed.name), role: String(parsed.role || 'Operator') };
        }
      }
    } catch {
      // ignore storage errors
    }
    return { name: 'User 1', role: 'Operator' };
  });
  const [editing, setEditing] = useState(false);
  const [draftName, setDraftName] = useState(profile.name);
  const [draftRole, setDraftRole] = useState(profile.role);

  const saveProfile = (e) => {
    e.preventDefault();
    const next = {
      name: draftName.trim() || 'User 1',
      role: draftRole.trim() || 'Operator',
    };
    setProfile(next);
    try {
      localStorage.setItem('opticid_operator_profile_v2', JSON.stringify(next));
    } catch {
      // ignore storage errors
    }
    setEditing(false);
    toast.success(`Updated profile to ${next.name} (${next.role}).`, 'User Profile');
  };

  return (
    <div className="sidebar-footer">
      <div className="sidebar-user-card">
        {!collapsed && editing ? (
          <form onSubmit={saveProfile} className="sidebar-user-edit">
            <input
              className="input"
              value={draftName}
              onChange={(e) => setDraftName(e.target.value)}
              placeholder="User name"
              aria-label="User name"
              style={{ height: 26, fontSize: 12, padding: '0 8px' }}
              autoFocus
            />
            <input
              className="input"
              value={draftRole}
              onChange={(e) => setDraftRole(e.target.value)}
              placeholder="Role"
              aria-label="User role"
              style={{ height: 26, fontSize: 11, padding: '0 8px' }}
            />
            <div style={{ display: 'flex', gap: 5, justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="btn btn-sm"
                style={{ height: 22, padding: '0 7px', fontSize: 10.5 }}
                onClick={() => {
                  setDraftName(profile.name);
                  setDraftRole(profile.role);
                  setEditing(false);
                }}
              >
                <X size={10} /> Cancel
              </button>
              <button type="submit" className="btn btn-primary btn-sm" style={{ height: 22, padding: '0 7px', fontSize: 10.5 }}>
                <Check size={10} /> Save
              </button>
            </div>
          </form>
        ) : (
          <div className="sidebar-user-row">
            <div
              className="sidebar-avatar"
              title={`${profile.name} · ${profile.role}`}
              onClick={collapsed ? onExpand : undefined}
            >
              {initialsFromName(profile.name)}
            </div>
            <div className="sidebar-user-meta">
              <div className="sidebar-user-name">{profile.name}</div>
              <div className="sidebar-user-role">{profile.role}</div>
            </div>
            <button
              type="button"
              className="sidebar-user-edit-btn"
              onClick={() => {
                setDraftName(profile.name);
                setDraftRole(profile.role);
                setEditing(true);
              }}
              title="Edit user name and role"
              aria-label="Edit user name and role"
            >
              <Pencil size={11} />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

function AppShell() {
  const toast = useToast();
  const [theme, setTheme] = useState(() => {
    try {
      const saved = localStorage.getItem('tracegrid_theme');
      if (saved === 'dark' || saved === 'light') return saved;
      return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
    } catch {
      return 'light';
    }
  });
  const [runsData, setRunsData] = useState({ default_run: '', runs: [] });
  const [run, setRun] = useState('');
  const [section, setSection] = useState('overview');
  const [overview, setOverview] = useState(null);
  const [camerasData, setCamerasData] = useState(null);
  const [datasetState, setDatasetState] = useState(null);
  const [selectedGid, setSelectedGid] = useState(null);
  const [identFilter, setIdentFilter] = useState({});
  const [mobileOpen, setMobileOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
    try {
      return localStorage.getItem('opticid_sidebar_collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [loading, setLoading] = useState(true);

  const toggleSidebar = () => {
    if (window.innerWidth <= 980) {
      setMobileOpen((o) => !o);
      return;
    }
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem('opticid_sidebar_collapsed', next ? '1' : '0');
      } catch {
        // ignore
      }
      return next;
    });
  };

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('tracegrid_theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const loadDatasetState = async () => {
    try {
      const res = await fetch('/api/annotate/state');
      if (!res.ok) return;
      const d = await res.json();
      if (d?.dataset) setDatasetState(d.dataset);
    } catch {
      // non-fatal background sync
    }
  };

  const loadRuns = async () => {
    try {
      const r = await fetch('/api/runs').then((res) => res.json());
      setRunsData(r);
      if (!run && r.default_run) setRun(r.default_run);
    } catch (e) {
      toast.error(e?.message || 'Unable to load pipeline runs from backend API', 'Connection Error');
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRuns();
    loadDatasetState();
  }, []);

  const refreshActiveRun = async (targetRun) => {
    if (!targetRun) return;
    setLoading(true);
    setOverview(null);
    setCamerasData(null);
    try {
      const [ov, cm] = await Promise.all([
        fetch(`/api/overview?run=${encodeURIComponent(targetRun)}`).then((r) => r.json()),
        fetch(`/api/cameras?run=${encodeURIComponent(targetRun)}`).then((r) => r.json()),
      ]);
      if (ov?.error) throw new Error(ov.error);
      setOverview(ov);
      setCamerasData(cm);
      setSelectedGid(ov?.top_identities?.[0]?.global_id || 1);
    } catch (e) {
      toast.error(e?.message || `Failed to load run "${targetRun}"`, 'Run Load Error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (run) refreshActiveRun(run);
  }, [run]);

  const navigate = (nextSection, opts = {}) => {
    setSection(nextSection);
    setMobileOpen(false);
    if (nextSection === 'identities') {
      setIdentFilter({ confidence: opts.confidence ?? '', multiOnly: Boolean(opts.multiOnly) });
    }
  };

  const inspectGid = (gid) => {
    setSelectedGid(gid);
    setIdentFilter({ confidence: '', multiOnly: false });
    setSection('identities');
    setMobileOpen(false);
  };

  const activeSec = SECTIONS.find((s) => s.id === section) || SECTIONS[0];
  const cameras = overview?.cameras?.map((c) => c.camera) || [];

  const pinSidebarOpen = () => {
    setSidebarCollapsed(false);
    try {
      localStorage.setItem('opticid_sidebar_collapsed', '0');
    } catch {
      // ignore
    }
  };

  const handleSidebarClick = (e) => {
    if (!sidebarCollapsed || window.innerWidth <= 980) return;
    if (e.target.closest('button, a, input, select, textarea, form')) return;
    pinSidebarOpen();
  };

  return (
    <div className={`shell ${sidebarCollapsed ? 'collapsed' : ''}`}>
      {mobileOpen && <div className="mobile-backdrop" onClick={() => setMobileOpen(false)} aria-hidden="true" />}
      <div className="sidebar-slot">
        <aside
          className={`sidebar ${mobileOpen ? 'open' : ''}`}
          onClick={handleSidebarClick}
        >
          <div className="brand">
            <div className="brand-title">
              <span className="brand-mark" aria-hidden="true">
                <svg width="21" height="21" viewBox="0 0 24 24" fill="none">
                  <circle cx="9.2" cy="12" r="5.8" stroke="currentColor" strokeWidth="2.1" />
                  <circle cx="14.8" cy="12" r="5.8" stroke="currentColor" strokeWidth="2.1" opacity="0.65" />
                  <circle cx="12" cy="12" r="2" fill="currentColor" />
                </svg>
              </span>
              <span className="brand-text">OpticID</span>
            </div>
            <button
              type="button"
              className="sidebar-icon-btn brand-toggle-btn"
              onClick={(e) => {
                e.stopPropagation();
                toggleSidebar();
              }}
              aria-label="Collapse sidebar"
              title="Collapse sidebar"
            >
              <PanelLeftClose size={15} />
            </button>
          </div>

          <nav className="nav-list" aria-label="Dashboard sections">
            {SECTIONS.map((s, idx) => {
              const Icon = s.icon;
              const showGroup = idx === 0 || SECTIONS[idx - 1].group !== s.group;
              const isActive = section === s.id;
              return (
                <React.Fragment key={s.id}>
                  {showGroup && (
                    <div className={`nav-group-slot ${idx === 0 ? 'first' : ''}`}>
                      <span className="nav-group-text">{s.group}</span>
                      {idx > 0 && <span className="nav-group-rule" aria-hidden="true" />}
                    </div>
                  )}
                  <button
                    className={`nav-btn ${isActive ? 'active' : ''}`}
                    onClick={() => navigate(s.id)}
                    title={s.label}
                  >
                    <span className="nav-icon-slot">
                      <Icon size={17} active={isActive} />
                    </span>
                    <span className="nav-label">{s.label}</span>
                  </button>
                </React.Fragment>
              );
            })}
          </nav>

          <SidebarFooterCard
            toast={toast}
            collapsed={sidebarCollapsed}
            onExpand={pinSidebarOpen}
          />
        </aside>
      </div>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <button
              type="button"
              className="mobile-only-toggle"
              onClick={() => setMobileOpen((o) => !o)}
              aria-label="Toggle navigation menu"
            >
              <Menu size={16} />
            </button>
            <div className="topbar-title">
              <h1>{activeSec.label}</h1>
            </div>
          </div>

          <div className="topbar-controls">
            <RunSelector runs={runsData.runs || []} value={run} onChange={setRun} loading={loading} />
            <button
              type="button"
              className="theme-toggle theme-toggle-icon"
              onClick={() => {
                const next = theme === 'dark' ? 'light' : 'dark';
                setTheme(next);
                toast.info(`Switched to ${next} appearance.`, 'Theme Updated', 2200);
              }}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
            </button>
            <button
              type="button"
              className="btn btn-refresh-action"
              onClick={async () => {
                await Promise.all([loadRuns(), loadDatasetState(), refreshActiveRun(run)]);
                toast.info(`Synchronized telemetry for ${run || 'workspace'}.`, 'Dashboard Refreshed', 2600);
              }}
              disabled={loading || !run}
              title="Reload active run and telemetry"
            >
              <RefreshCw size={13} className={loading ? 'spin' : ''} />
              <span>{loading ? 'Syncing' : 'Refresh'}</span>
            </button>
          </div>
        </header>

        <main className="content" key={`${section}-${run}`}>
          {section === 'overview' && (
            <OverviewView
              run={run}
              overview={overview}
              loading={loading}
              datasetState={datasetState}
              onNavigate={navigate}
              onSelectGid={inspectGid}
            />
          )}
          {section === 'live' && (
            <LiveMonitoringView run={run} camerasData={camerasData} loading={loading} onSelectGid={inspectGid} />
          )}
          {section === 'annotate' && (
            <AnnotateAndTrainView run={run} onDatasetChanged={setDatasetState} />
          )}
          {section === 'identities' && (
            <IdentitiesView
              run={run}
              cameras={cameras}
              initialFilter={identFilter}
              selectedGid={selectedGid}
              onSelectGid={setSelectedGid}
            />
          )}
          {section === 'transitions' && (
            <TransitionsView run={run} onSelectGid={inspectGid} />
          )}
          {section === 'gallery' && (
            <GalleryView run={run} cameras={cameras} onSelectGid={inspectGid} />
          )}
          {section === 'videos' && (
            <VideoViewerView run={run} onSelectGid={inspectGid} />
          )}
          {section === 'mismatches' && (
            <MismatchesView run={run} onSelectGid={inspectGid} />
          )}
          {section === 'analytics' && (
            <AnalyticsView run={run} />
          )}
          {section === 'history' && (
            <HistoryView runs={runsData.runs || []} currentRun={run} loading={loading} onSelectRun={(r) => { setRun(r); setSection('overview'); }} />
          )}
          {section === 'system' && <SystemView datasetState={datasetState} />}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <AppShell />
    </ToastProvider>
  );
}
