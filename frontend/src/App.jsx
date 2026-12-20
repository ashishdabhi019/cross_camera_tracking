import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle, BarChart3, Camera, Check, ChevronDown, Clock, Cpu, Film,
  GitCompareArrows, LayoutDashboard, LayoutGrid, Menu, RefreshCw, Users, Waypoints,
} from 'lucide-react';
import {
  AnalyticsView, HistoryView, IdentitiesView, MismatchesView,
  OverviewView, SystemView, TransitionsView,
} from './components/AnalysisViews.jsx';
import { GalleryView, LiveMonitoringView, VideoViewerView } from './components/VideoAndLiveViews.jsx';

const SECTIONS = [
  { id: 'overview', group: 'Workspace', label: 'Overview', icon: LayoutDashboard, desc: 'Global summary, confidence tiers, and camera outputs' },
  { id: 'live', group: 'Workspace', label: 'Live Camera Monitoring', icon: Camera, desc: 'Multi-camera streams, live bounding boxes, and frame inspector' },
  { id: 'identities', group: 'Identity Tracking', label: 'Global Person Identities', icon: Users, desc: 'Cross-camera person registry, local track IDs, and reviews' },
  { id: 'transitions', group: 'Identity Tracking', label: 'Cross-Camera History', icon: GitCompareArrows, desc: 'Camera transition matrix, timeline, and movement logs' },
  { id: 'gallery', group: 'Identity Tracking', label: 'Detection Gallery', icon: LayoutGrid, desc: 'Appearance snapshots and rendered multi-camera sheets' },
  { id: 'videos', group: 'Identity Tracking', label: 'Annotated Video Viewer', icon: Film, desc: 'Frame-accurate video scrubber with toggleable ID overlays' },
  { id: 'mismatches', group: 'Identity Tracking', label: 'Identity Mismatch Analysis', icon: AlertTriangle, desc: 'Uncertain pairs, ambiguity deferrals, and low-purity tracks' },
  { id: 'analytics', group: 'Evaluation & System', label: 'Analytics', icon: BarChart3, desc: 'Similarity distributions, activity curves, and GT accuracy' },
  { id: 'history', group: 'Evaluation & System', label: 'Local History', icon: Clock, desc: 'Saved pipeline runs and configuration audit' },
  { id: 'system', group: 'Evaluation & System', label: 'System Performance', icon: Cpu, desc: 'CPU, memory, disk telemetry, weights, and cache inventory' },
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

export default function App() {
  const [runsData, setRunsData] = useState({ default_run: '', runs: [] });
  const [run, setRun] = useState('');
  const [section, setSection] = useState('overview');
  const [overview, setOverview] = useState(null);
  const [camerasData, setCamerasData] = useState(null);
  const [selectedGid, setSelectedGid] = useState(null);
  const [identFilter, setIdentFilter] = useState({});
  const [mobileOpen, setMobileOpen] = useState(false);
  const [loading, setLoading] = useState(true);

  const loadRuns = async () => {
    const r = await fetch('/api/runs').then((res) => res.json());
    setRunsData(r);
    if (!run && r.default_run) setRun(r.default_run);
  };

  useEffect(() => { loadRuns(); }, []);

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
      setOverview(ov);
      setCamerasData(cm);
      setSelectedGid(ov?.top_identities?.[0]?.global_id || 1);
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

  return (
    <div className="shell">
      {mobileOpen && <div className="mobile-backdrop" onClick={() => setMobileOpen(false)} aria-hidden="true" />}
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-title">
            <span className="brand-mark"><Waypoints size={15} strokeWidth={2.1} /></span>
            <span>TraceGrid</span>
          </div>
          <div className="brand-sub">Cross-Camera Person Re-ID</div>
        </div>

        <nav className="nav-list" aria-label="Dashboard sections">
          {SECTIONS.map((s, idx) => {
            const Icon = s.icon;
            const showGroup = idx === 0 || SECTIONS[idx - 1].group !== s.group;
            return (
              <React.Fragment key={s.id}>
                {showGroup && <div className="nav-group-label">{s.group}</div>}
                <button
                  className={`nav-btn ${section === s.id ? 'active' : ''}`}
                  onClick={() => navigate(s.id)}
                >
                  <Icon size={15} />
                  <span>{s.label}</span>
                </button>
              </React.Fragment>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-run-box">
            <div className="sidebar-run-top">
              <span className={`run-dot ${loading ? 'loading' : ''}`} />
              <span className="mono">{run || '—'}</span>
            </div>
            <div className="sidebar-run-sub mono">
              {overview
                ? `${overview.summary.n_identities} GIDs · ${overview.summary.n_tracklets} tracklets · ${cameras.length} cams`
                : 'Loading run telemetry...'}
            </div>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <button className="btn mobile-toggle" onClick={() => setMobileOpen((o) => !o)} aria-label="Toggle menu">
              <Menu size={15} />
            </button>
            <div className="topbar-title">
              <h1>{activeSec.label}</h1>
              <p>{activeSec.desc}</p>
            </div>
          </div>

          <div className="topbar-controls">
            <RunSelector runs={runsData.runs || []} value={run} onChange={setRun} loading={loading} />
            <button
              type="button"
              className="btn btn-refresh-action"
              onClick={() => Promise.all([loadRuns(), refreshActiveRun(run)])}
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
            <OverviewView run={run} overview={overview} loading={loading} onNavigate={navigate} onSelectGid={inspectGid} />
          )}
          {section === 'live' && (
            <LiveMonitoringView run={run} camerasData={camerasData} loading={loading} onSelectGid={inspectGid} />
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
          {section === 'system' && <SystemView />}
        </main>
      </div>
    </div>
  );
}
