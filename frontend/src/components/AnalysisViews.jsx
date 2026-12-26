import React, { useEffect, useState } from 'react';
import {
  Activity, AlertTriangle, ArrowRight, Check, CheckCircle2, Cpu, Database, Eye, Flag,
  GitCompareArrows, HardDrive, Layers, RotateCcw, Search, ShieldCheck, Users, X,
} from 'lucide-react';
import { LuVideo } from 'react-icons/lu';
import {
  ActivityLineChart, CameraBreakdownChart, ConfidenceDonutChart,
  SimilarityHistogramChart, SimpleBarHistogram,
} from './Charts.jsx';
import { Pagination } from './Pagination.jsx';
import { useToast } from './Toast.jsx';
import { gidColorStyle } from './VideoAndLiveViews.jsx';
import {
  AnalyticsSkeleton, GridCardsSkeleton, ImageWithSkeleton,
  OverviewSkeleton, SplitSkeleton, TableSkeleton,
} from './Skeletons.jsx';

function AnimatedNumber({ value, decimals = 0, suffix = '', duration = 760, useGrouping = true }) {
  const target = Number(value) || 0;
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    let raf = 0;
    const t0 = performance.now();
    const tick = (now) => {
      const p = Math.min(1, (now - t0) / duration);
      const eased = 1 - Math.pow(1 - p, 4);
      setDisplay(target * eased);
      if (p < 1) {
        raf = requestAnimationFrame(tick);
      } else {
        setDisplay(target);
      }
    };
    setDisplay(0);
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, duration]);

  const formatted = decimals > 0
    ? display.toFixed(decimals)
    : useGrouping
      ? Math.round(display).toLocaleString()
      : String(Math.round(display));

  return <>{formatted}{suffix}</>;
}

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

function tierBadgeClass(tier) {
  if (tier === 'confirmed') return 'badge-good';
  if (tier === 'probable') return 'badge-info';
  if (tier === 'uncertain') return 'badge-warn';
  if (tier === 'rejected') return 'badge-danger';
  return '';
}

const TIER_ORDER = ['confirmed', 'probable', 'uncertain', 'rejected', 'single', 'orphan'];
const TIER_SHADES = {
  confirmed: 'var(--c-emerald)',
  probable: 'var(--c-teal)',
  uncertain: 'var(--c-amber)',
  rejected: 'var(--c-rose)',
  single: '#64748b',
  orphan: 'var(--border-strong)',
};

export function OverviewView({ run, overview, loading, datasetState, onNavigate, onSelectGid }) {
  const [topPage, setTopPage] = useState(0);
  const [topPageSize, setTopPageSize] = useState(4);
  if (loading || !overview) return <OverviewSkeleton />;
  const s = overview.summary || {};
  const tiers = s.confidence_tiers || {};
  const totalT = Math.max(Object.values(tiers).reduce((a, b) => a + b, 0), 1);
  const mIdent = overview.metrics?.identity?.final;
  const mCluster = overview.metrics?.tracklet_level?.cluster;
  const topIds = overview.top_identities || [];
  const safeTopPage = Math.min(topPage, Math.max(0, Math.ceil(topIds.length / topPageSize) - 1));
  const pagedTopIds = topIds.slice(safeTopPage * topPageSize, (safeTopPage + 1) * topPageSize);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Global Identities <span className="kpi-icon-pill kpi-pill-blue"><Users size={13} /></span></div>
          <div className="kpi-value"><AnimatedNumber value={s.n_identities ?? 0} /></div>
          <div className="kpi-hint">{s.n_identities_multi_camera ?? 0} cross-camera matched</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Tracklets <span className="kpi-icon-pill kpi-pill-violet"><Layers size={13} /></span></div>
          <div className="kpi-value"><AnimatedNumber value={s.n_tracklets ?? 0} /></div>
          <div className="kpi-hint">{s.n_orphan_tracklets ?? 0} low-embedding orphans</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Total Detections <span className="kpi-icon-pill kpi-pill-teal"><Eye size={13} /></span></div>
          <div className="kpi-value"><AnimatedNumber value={overview.total_detections || 0} /></div>
          <div className="kpi-hint">mean quality {overview.mean_quality} · purity {(overview.mean_purity * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Uncertain Warnings <span className="kpi-icon-pill kpi-pill-amber"><AlertTriangle size={13} /></span></div>
          <div className="kpi-value"><AnimatedNumber value={s.n_uncertain_pairs ?? 0} /></div>
          <div className="kpi-hint">ambiguous / short pairs held back</div>
        </div>
        {mIdent && (
          <div className="kpi-card">
            <div className="kpi-label">Measured Accuracy <span className="kpi-icon-pill kpi-pill-emerald"><ShieldCheck size={13} /></span></div>
            <div className="kpi-value" style={{ color: 'var(--c-emerald)' }}>
              <AnimatedNumber value={mIdent.accuracy * 100} decimals={1} suffix="%" />
            </div>
            <div className="kpi-hint mono">
              IDF1 {(mIdent.idf1 * 100).toFixed(1)}% · HOTA {((mIdent.hota || 0) * 100).toFixed(1)}% · Pur {mCluster ? (mCluster.purity * 100).toFixed(1) : '-'}%
            </div>
          </div>
        )}
      </div>

      <div className="grid-2">
        {Object.keys(tiers).length > 0 && (
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Confidence Tier Breakdown</h3>
              <span className="card-sub">Click any tier to filter identities</span>
            </div>
            <ConfidenceDonutChart
              tiers={tiers}
              onSelectTier={(k) => onNavigate('identities', { confidence: k })}
            />
          </div>
        )}

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Per-Camera Identity &amp; Track Overview</h3>
            <span className="card-sub">Global IDs vs local tracker segments</span>
          </div>
          <CameraBreakdownChart
            cameras={overview.cameras}
            onSelectCamera={() => onNavigate('live')}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Dataset, Annotation Progress &amp; Model Versions</h3>
          <button className="btn btn-sm" onClick={() => onNavigate('annotate')}>Open Annotate &amp; Retrain</button>
        </div>
        {!datasetState ? (
          <div className="card-sub">Loading dataset inventory...</div>
        ) : (
          <div className="grid-2">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 8 }}>
                <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px' }}>
                  <div className="kpi-label" style={{ fontSize: 10 }}>Re-ID Train</div>
                  <div className="tnum" style={{ fontWeight: 700, fontSize: 16, marginTop: 2 }}>
                    <AnimatedNumber value={datasetState.reid_train?.identities || 0} /> IDs
                  </div>
                  <div className="card-sub tnum">{datasetState.reid_train?.images || 0} crops</div>
                </div>
                <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px' }}>
                  <div className="kpi-label" style={{ fontSize: 10 }}>Clean Val Split</div>
                  <div className="tnum" style={{ fontWeight: 700, fontSize: 16, marginTop: 2 }}>
                    <AnimatedNumber value={datasetState.splits?.val_clean_25fps?.identities ?? datasetState.splits?.tune_boxes?.identities ?? 0} /> IDs
                  </div>
                  <div className="card-sub tnum">{datasetState.splits?.val_clean_25fps?.boxes ?? datasetState.splits?.tune_boxes?.boxes ?? 0} boxes</div>
                </div>
                <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: '8px 10px' }}>
                  <div className="kpi-label" style={{ fontSize: 10 }}>Held-Out Test</div>
                  <div className="tnum" style={{ fontWeight: 700, fontSize: 16, marginTop: 2 }}>
                    <AnimatedNumber value={datasetState.splits?.test_clean_25fps?.identities ?? datasetState.splits?.test_boxes?.identities ?? 0} /> IDs
                  </div>
                  <div className="card-sub tnum">{datasetState.splits?.test_clean_25fps?.boxes ?? datasetState.splits?.test_boxes?.boxes ?? 0} boxes</div>
                </div>
              </div>

              <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6 }}>
                  <span style={{ fontWeight: 600 }}>Annotation Workspace Progress</span>
                  <span className="mono tnum" style={{ color: 'var(--ink-secondary)' }}>
                    {(datasetState.annotation_progress?.labeled || 0) + (datasetState.annotation_progress?.reviewed || 0)} / {datasetState.annotation_progress?.total || 0} done · {datasetState.annotation_progress?.boxes || 0} boxes
                  </span>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(100, (((datasetState.annotation_progress?.labeled || 0) + (datasetState.annotation_progress?.reviewed || 0)) / Math.max(datasetState.annotation_progress?.total || 1, 1)) * 100)}%`,
                      background: 'var(--c-emerald)',
                    }}
                  />
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 8 }}>
                  <span className="badge badge-warn tnum">Unlabeled: {datasetState.annotation_progress?.unlabeled || 0}</span>
                  <span className="badge badge-info tnum">Labeled: {datasetState.annotation_progress?.labeled || 0}</span>
                  <span className="badge badge-good tnum">Reviewed: {datasetState.annotation_progress?.reviewed || 0}</span>
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: 12 }}>Class Balance (Top IDs)</span>
                  <span className="card-sub tnum">{(datasetState.class_balance || []).length} classes</span>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                  {(datasetState.class_balance || []).slice(0, 5).map((c) => {
                    const mx = Math.max(...(datasetState.class_balance || []).map((x) => x.count), 1);
                    return (
                      <div key={c.label} style={{ display: 'grid', gridTemplateColumns: '76px 1fr 38px', gap: 8, alignItems: 'center', fontSize: 11.5 }}>
                        <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{c.label}</span>
                        <div className="progress-track"><div className="progress-fill" style={{ width: `${(c.count / mx) * 100}%`, background: 'var(--c-teal)' }} /></div>
                        <span className="mono tnum" style={{ textAlign: 'right', color: 'var(--ink-secondary)' }}>{c.count}</span>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                  <span style={{ fontWeight: 600, fontSize: 12 }}>Model Versions</span>
                  <span className="card-sub tnum">{(datasetState.model_versions || []).length} logged</span>
                </div>
                {(datasetState.model_versions || []).slice(-2).reverse().map((v) => (
                  <div key={v.version} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, padding: '3px 0' }}>
                    <span style={{ fontWeight: 600 }}>{v.version}</span>
                    <span className="tnum" style={{ color: 'var(--ink-secondary)' }}>
                      R1 {v.val_metrics?.proto_rank1 != null ? `${(v.val_metrics.proto_rank1 * 100).toFixed(1)}%` : '—'} · mAP {v.val_metrics?.proto_mAP != null ? `${(v.val_metrics.proto_mAP * 100).toFixed(1)}%` : '—'}
                    </span>
                    <span className={`badge ${v.promoted ? 'badge-good' : 'badge-warn'}`} style={{ fontSize: 10, padding: '1px 6px' }}>
                      {v.promoted ? 'active' : 'rejected'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <LuVideo size={16} />
            Camera Feeds & Outputs ({(overview.cameras || []).length})
          </h3>
          <button className="btn btn-sm" onClick={() => onNavigate('live')}>Open Live Grid</button>
        </div>
        <div className="grid-2">
          {(overview.cameras || []).map((c) => (
            <div
              key={c.camera}
              className="card-interactive"
              style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 12, display: 'grid', gridTemplateColumns: '144px 1fr', gap: 12, alignItems: 'center', cursor: 'pointer' }}
              onClick={() => onNavigate('live')}
            >
              <div className="video-stage" style={{ height: 84 }}>
                <ImageWithSkeleton
                  src={`/api/frame?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(c.camera)}&frame=${c.sample_frame}&annotate=1&width=420`}
                  alt={c.camera}
                  style={{ width: '100%', height: 84, objectFit: 'cover', display: 'block' }}
                />
              </div>
              <div>
                <div style={{ fontWeight: 600, fontSize: 13 }}>{c.camera}</div>
                <div className="card-sub mono" style={{ marginTop: 3 }}>
                  {c.width}×{c.height} · {c.fps} fps · {fmtTime(c.duration_sec)}
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 8 }}>
                  <span className="badge mono">{c.detections.toLocaleString()} dets</span>
                  <span className="badge mono">{c.unique_global_ids} GIDs</span>
                  <span className="badge mono">{c.unique_local_ids} local</span>
                  <span className="badge mono">conf {c.mean_conf}</span>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Verified Multi-Camera Identities (Top Sightings)</h3>
          <button className="btn btn-sm" onClick={() => onNavigate('identities', { multiOnly: true })}>View All Multi-Camera</button>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(225px, 1fr))', gap: 12 }}>
          {pagedTopIds.map((id) => (
            <div key={id.global_id} className="card-interactive" style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 10, cursor: 'pointer' }} onClick={() => onSelectGid(id.global_id)}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                <span className="badge mono" style={gidColorStyle(id.global_id)}>G{id.global_id}</span>
                <span className={`badge ${tierBadgeClass(id.confidence)}`}>{id.confidence}</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 4, height: 86, marginBottom: 8 }}>
                {(id.snapshots || []).slice(0, 3).map((s, idx) => (
                  <ImageWithSkeleton
                    key={idx}
                    src={`/api/crop?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(s.camera)}&frame=${s.frame}&x1=${s.box[0]}&y1=${s.box[1]}&x2=${s.box[2]}&y2=${s.box[3]}`}
                    alt={`G${id.global_id}`}
                    style={{ width: '100%', height: 86, objectFit: 'cover', borderRadius: 4, display: 'block' }}
                  />
                ))}
              </div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
                {id.camera_count} cams · {id.tracklet_count} tracklets · {id.detection_count} dets
              </div>
              <div style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 2 }} className="mono">
                {fmtTime(id.first_sec)} – {fmtTime(id.last_sec)}
              </div>
            </div>
          ))}
        </div>
        <Pagination
          compact
          total={topIds.length}
          page={safeTopPage}
          pageSize={topPageSize}
          pageSizes={[4, 8, 12]}
          onPageChange={setTopPage}
          onPageSizeChange={(sz) => { setTopPageSize(sz); setTopPage(0); }}
          unit="identities"
        />
      </div>
    </div>
  );
}

export function IdentitiesView({ run, cameras, initialFilter, selectedGid, onSelectGid }) {
  const toast = useToast();
  const [q, setQ] = useState('');
  const [multiOnly, setMultiOnly] = useState(Boolean(initialFilter?.multiOnly));
  const [confidence, setConfidence] = useState(initialFilter?.confidence || '');
  const [camera, setCamera] = useState('');
  const [sortBy, setSortBy] = useState('cameras');
  const [listData, setListData] = useState(null);
  const [detail, setDetail] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [note, setNote] = useState('');
  const [saving, setSaving] = useState(false);
  const [cropModal, setCropModal] = useState(null);
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(10);
  const [trackPage, setTrackPage] = useState(0);
  const [trackPageSize, setTrackPageSize] = useState(6);

  useEffect(() => {
    if (!cropModal) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setCropModal(null); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [cropModal]);

  useEffect(() => {
    if (initialFilter?.confidence !== undefined) setConfidence(initialFilter.confidence);
    if (initialFilter?.multiOnly !== undefined) setMultiOnly(initialFilter.multiOnly);
    setPage(0);
  }, [initialFilter]);

  const loadList = (targetPage = page, targetSize = pageSize) => {
    const url = `/api/identities?run=${encodeURIComponent(run)}&q=${encodeURIComponent(q)}&multi_only=${multiOnly ? '1' : '0'}&confidence=${encodeURIComponent(confidence)}&camera=${encodeURIComponent(camera)}&sort=${sortBy}&limit=${targetSize}&offset=${targetPage * targetSize}`;
    fetch(url).then((r) => r.json()).then((d) => {
      setListData(d);
      if (!selectedGid && d.items?.length) onSelectGid(d.items[0].global_id);
    });
  };

  useEffect(() => {
    setPage(0);
  }, [run, q, multiOnly, confidence, camera, sortBy]);

  useEffect(() => {
    setListData(null);
    loadList(page, pageSize);
  }, [run, q, multiOnly, confidence, camera, sortBy, page, pageSize]);

  useEffect(() => {
    if (!selectedGid) return;
    setDetailLoading(true);
    setTrackPage(0);
    fetch(`/api/identity?run=${encodeURIComponent(run)}&gid=${selectedGid}`)
      .then((r) => r.ok ? r.json() : null)
      .then((d) => {
        setDetail(d);
        setNote(d?.review?.note || '');
      })
      .finally(() => setDetailLoading(false));
  }, [run, selectedGid]);

  const submitReview = async (status) => {
    if (!detail?.identity) return;
    setSaving(true);
    try {
      const res = await fetch(`/api/identities/review?run=${encodeURIComponent(run)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ global_id: detail.identity.global_id, status, note }),
      });
      if (!res.ok) throw new Error('Failed to save review log');
      loadList();
      const d = await fetch(`/api/identity?run=${encodeURIComponent(run)}&gid=${detail.identity.global_id}`).then((r) => r.json());
      setDetail(d);
      if (status === 'flagged_mismatch') {
        toast.warning(`G${detail.identity.global_id} flagged as mismatch in local review_log.json`, 'Identity Flagged');
      } else {
        toast.success(`G${detail.identity.global_id} marked verified in review_log.json`, 'Identity Verified');
      }
    } catch (e) {
      toast.error(e.message || 'Could not save review', 'Save Error');
    } finally {
      setSaving(false);
    }
  };

  const idInfo = detail?.identity;
  const hasFilters = Boolean(q || multiOnly || confidence || camera);
  const clearFilters = () => {
    setQ('');
    setMultiOnly(false);
    setConfidence('');
    setCamera('');
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card" style={{ padding: '12px 16px', display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
        <div className="search-field">
          <Search size={14} />
          <input className="input" style={{ width: 220 }} placeholder="Search G26, L45, camera..." value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <button className={`btn ${multiOnly ? 'btn-primary' : ''}`} onClick={() => setMultiOnly((v) => !v)}>
          Multi-Camera Only
        </button>
        <select className="select" value={confidence} onChange={(e) => setConfidence(e.target.value)}>
          <option value="">All confidence tiers</option>
          {TIER_ORDER.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <select className="select" value={camera} onChange={(e) => setCamera(e.target.value)}>
          <option value="">All cameras</option>
          {cameras.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <select className="select" value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
          <option value="cameras">Sort: Most Cameras</option>
          <option value="detections">Sort: Most Detections</option>
          <option value="quality">Sort: Best Quality</option>
          <option value="first_seen">Sort: First Seen</option>
          <option value="gid">Sort: Global ID</option>
        </select>
        {hasFilters && (
          <button className="btn" onClick={clearFilters}>
            <RotateCcw size={13} /> Reset
          </button>
        )}
        <span className="card-sub mono" style={{ marginLeft: 'auto' }}>{listData ? `${listData.total} identities` : 'Loading...'}</span>
      </div>

      {!listData ? (
        <SplitSkeleton />
      ) : listData.items.length === 0 ? (
        <div className="card">
          <div className="empty-state">
            <div className="empty-state-icon"><Search size={18} /></div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>No matching global identities</div>
            <div className="card-sub">Adjust your search query, camera, or confidence tier filter.</div>
            {hasFilters && (
              <button className="btn btn-sm" style={{ marginTop: 6 }} onClick={clearFilters}>
                <RotateCcw size={12} /> Clear Filters
              </button>
            )}
          </div>
        </div>
      ) : (
        <div className="identities-split">
          <div className="card identity-list-pane">
            <div className="table-wrap" style={{ overflowX: 'hidden' }}>
              <table className="table identity-table">
                <colgroup>
                  <col style={{ width: '56px' }} />
                  <col style={{ width: '82px' }} />
                  <col />
                  <col style={{ width: '82px' }} />
                  <col style={{ width: '50px' }} />
                  <col style={{ width: '98px' }} />
                </colgroup>
                <thead>
                  <tr>
                    <th>GID</th>
                    <th>Cameras</th>
                    <th>Local IDs</th>
                    <th>Tier</th>
                    <th>Dets</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {listData.items.map((it) => {
                    const camCodes = it.cameras.map((c) => c.replace('bullpen_camera_', 'BC').replace('entrance_camera_', 'EC').replace('_camera_', 'C')).join(', ');
                    const localText = Object.entries(it.local_ids || {})
                      .map(([c, ls]) => `${c.replace('bullpen_camera_', 'B').replace('entrance_camera_', 'E')}: ${ls.slice(0, 3).join(', ')}`)
                      .join(' · ');
                    return (
                      <tr
                        key={it.global_id}
                        className={`clickable ${selectedGid === it.global_id ? 'selected' : ''}`}
                        onClick={() => onSelectGid(it.global_id)}
                      >
                        <td><span className="badge mono" style={gidColorStyle(it.global_id)}>G{it.global_id}</span></td>
                        <td className="identity-wrap-cell" title={it.cameras.join(', ')}>
                          <div className="mono nowrap" style={{ fontSize: 11 }}>{it.camera_count} cams</div>
                          <div style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>{camCodes}</div>
                        </td>
                        <td className="mono identity-wrap-cell" style={{ fontSize: 10.5 }}>
                          {localText}
                        </td>
                        <td><span className={`badge ${tierBadgeClass(it.confidence)}`}>{it.confidence}</span></td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{it.detection_count}</td>
                        <td>
                          {it.review ? (
                            it.review.status === 'verified' ? (
                              <span className="badge badge-solid-good"><CheckCircle2 size={10} strokeWidth={2.5} /> Verified</span>
                            ) : (
                              <span className="badge badge-solid-danger"><Flag size={10} /> Flagged</span>
                            )
                          ) : (
                            <span className="card-sub">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div style={{ padding: '0 14px 12px' }}>
              <Pagination
                total={listData.total || 0}
                page={page}
                pageSize={pageSize}
                pageSizes={[10, 20, 50, 100]}
                onPageChange={setPage}
                onPageSizeChange={setPageSize}
                unit="identities"
              />
            </div>
          </div>

          <div className="card identity-detail-pane">
            {detailLoading || !idInfo ? (
              <div style={{ padding: 18 }}>
                <TableSkeleton rows={6} />
              </div>
            ) : (
              <>
                <div className="identity-detail-header">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 10 }}>
                    <div>
                      <h2 style={{ margin: 0, fontSize: 19, letterSpacing: '-0.02em', display: 'inline-flex', alignItems: 'center', gap: 8 }} className="mono">
                        <span>Global ID</span>
                        <span className="badge mono" style={{ ...gidColorStyle(idInfo.global_id), fontSize: 14, padding: '3px 10px' }}>G{idInfo.global_id}</span>
                      </h2>
                      <div className="card-sub mono" style={{ marginTop: 2 }}>
                        {idInfo.camera_count} cameras · {idInfo.tracklet_count} tracklets · {idInfo.detection_count} detections · {fmtTime(idInfo.first_sec)} – {fmtTime(idInfo.last_sec)}
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      <span className={`badge ${tierBadgeClass(idInfo.confidence) || 'badge-solid'}`}>{idInfo.confidence}</span>
                      <span className="badge mono">pur {(idInfo.mean_purity * 100).toFixed(1)}%</span>
                      <span className="badge mono">q {idInfo.mean_quality.toFixed(2)}</span>
                    </div>
                  </div>

                  <div className="identity-review-bar">
                    <input
                      className="input"
                      style={{ flex: 1, minWidth: 170, height: 34 }}
                      placeholder="Add operator verification note..."
                      value={note}
                      onChange={(e) => setNote(e.target.value)}
                    />
                    <button className="btn btn-primary btn-sm" style={{ height: 34 }} disabled={saving} onClick={() => submitReview('verified')}>
                      <Check size={13} /> Verify Identity
                    </button>
                    <button className="btn btn-sm" style={{ height: 34 }} disabled={saving} onClick={() => submitReview('flagged_mismatch')}>
                      <Flag size={13} /> Flag Mismatch
                    </button>
                  </div>
                  {detail.review && (
                    <div className="card-sub mono" style={{ fontSize: 11, display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                      {detail.review.status === 'verified' ? (
                        <span className="badge badge-solid-good"><CheckCircle2 size={11} strokeWidth={2.5} /> Verified</span>
                      ) : (
                        <span className="badge badge-solid-danger"><Flag size={10} /> {detail.review.status}</span>
                      )}
                      <span>Saved at {detail.review.updated_at}</span>
                    </div>
                  )}
                </div>

                <div className="identity-detail-body">
                  <div>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                      <span className="card-sub">Appearance Snapshots Across Cameras</span>
                      <span className="card-sub">Click any crop for frame context</span>
                    </div>
                    <div className="crop-strip">
                      {(idInfo.snapshots || []).map((s, idx) => (
                        <button
                          key={idx}
                          type="button"
                          className="crop-thumb"
                          style={{ padding: 0, textAlign: 'left', cursor: 'pointer' }}
                          onClick={() => setCropModal({ gid: idInfo.global_id, snap: s })}
                        >
                          <ImageWithSkeleton
                            src={`/api/crop?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(s.camera)}&frame=${s.frame}&x1=${s.box[0]}&y1=${s.box[1]}&x2=${s.box[2]}&y2=${s.box[3]}`}
                            alt=""
                            style={{ width: '100%', height: 144, objectFit: 'cover', display: 'block' }}
                          />
                          <div className="crop-thumb-meta mono">
                            <div>{s.camera.replace('_camera_', 'C')}</div>
                            <div>L{s.local_id} · {s.conf.toFixed(2)}</div>
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {idInfo.gallery_file && (
                    <div>
                      <div className="card-sub" style={{ marginBottom: 6 }}>Rendered Gallery Sheet ({idInfo.gallery_file})</div>
                      <img
                        src={`/api/asset?run=${encodeURIComponent(run)}&file=${encodeURIComponent(idInfo.gallery_file)}`}
                        alt={`Gallery G${idInfo.global_id}`}
                        style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
                      />
                    </div>
                  )}

                  <div>
                    <div className="card-sub" style={{ marginBottom: 6 }}>Tracklets & Local IDs</div>
                    <div className="table-wrap">
                      <table className="table">
                        <thead>
                          <tr>
                            <th>Tracklet</th>
                            <th>Camera</th>
                            <th>Local</th>
                            <th>Time</th>
                            <th>Obs / Emb</th>
                            <th>Conf / Q</th>
                            <th>Purity</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(detail.tracklets || [])
                            .slice(trackPage * trackPageSize, (trackPage + 1) * trackPageSize)
                            .map((t) => (
                            <tr key={t.tracklet_id}>
                              <td className="mono nowrap">#{t.tracklet_id}{t.segment > 0 ? `.${t.segment}` : ''}</td>
                              <td className="nowrap">{t.camera}</td>
                              <td className="mono nowrap">L{t.local_id}</td>
                              <td className="mono nowrap" style={{ fontSize: 11 }}>{fmtTime(t.start_sec)}–{fmtTime(t.end_sec)}</td>
                              <td className="mono nowrap">{t.n_obs} / {t.n_embeddings}</td>
                              <td className="mono nowrap">{t.mean_conf.toFixed(2)} / {t.mean_quality.toFixed(2)}</td>
                              <td className="mono nowrap">{(t.purity * 100).toFixed(0)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                    {(detail.tracklets || []).length > trackPageSize && (
                      <Pagination
                        compact
                        total={(detail.tracklets || []).length}
                        page={trackPage}
                        pageSize={trackPageSize}
                        pageSizes={[6, 12, 24]}
                        onPageChange={setTrackPage}
                        onPageSizeChange={setTrackPageSize}
                        unit="tracklets"
                      />
                    )}
                  </div>

                  {detail.similarity_matrix?.tids?.length > 1 && (
                    <div>
                      <div className="card-sub" style={{ marginBottom: 6 }}>Pairwise Matching Confidence (similarity.npz)</div>
                      <div className="table-wrap">
                        <table className="table mono" style={{ fontSize: 11 }}>
                          <thead>
                            <tr>
                              <th>TID</th>
                              {detail.similarity_matrix.tids.map((tid) => <th key={tid}>#{tid}</th>)}
                            </tr>
                          </thead>
                          <tbody>
                            {detail.similarity_matrix.tids.map((tid, ri) => (
                              <tr key={tid}>
                                <th>#{tid}</th>
                                {detail.similarity_matrix.values[ri].map((val, ci) => (
                                  <td
                                    key={ci}
                                    style={{
                                      background: val != null && val >= 0.46 ? 'var(--emerald-soft)' : val != null && val >= 0.35 ? 'var(--amber-soft)' : undefined,
                                      color: val != null && val >= 0.46 ? 'var(--c-emerald)' : val != null && val >= 0.35 ? 'var(--c-amber)' : undefined,
                                      fontWeight: val != null && val >= 0.46 ? 700 : 400,
                                    }}
                                  >
                                    {val === null ? '—' : val.toFixed(3)}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {cropModal && (
        <div className="modal-backdrop" onClick={() => setCropModal(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span className="badge mono" style={gidColorStyle(cropModal.gid)}>G{cropModal.gid}</span>
                <span>{cropModal.snap.camera} · Frame {cropModal.snap.frame} (L{cropModal.snap.local_id})</span>
              </h3>
              <button className="btn btn-sm" onClick={() => setCropModal(null)} aria-label="Close">
                <X size={14} /> Close
              </button>
            </div>
            <div className="video-stage">
              <ImageWithSkeleton
                src={`/api/frame?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(cropModal.snap.camera)}&frame=${cropModal.snap.frame}&annotate=1&gid=${cropModal.gid}&width=1080`}
                alt={`G${cropModal.gid}`}
                style={{ width: '100%', height: 'auto', display: 'block' }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function TransitionsView({ run, onSelectGid }) {
  const [data, setData] = useState(null);
  const [camFilter, setCamFilter] = useState('');
  const [evPage, setEvPage] = useState(0);
  const [evPageSize, setEvPageSize] = useState(10);
  const [timelineMissing, setTimelineMissing] = useState(false);

  useEffect(() => {
    setData(null);
    setEvPage(0);
    setTimelineMissing(false);
    fetch(`/api/transitions?run=${encodeURIComponent(run)}`).then((r) => r.json()).then(setData);
  }, [run]);

  if (!data) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <TableSkeleton rows={6} />
        <TableSkeleton rows={8} />
      </div>
    );
  }
  const events = (data.events || []).filter((e) => !camFilter || e.from_camera === camFilter || e.to_camera === camFilter);
  const pagedEvents = events.slice(evPage * evPageSize, (evPage + 1) * evPageSize);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-header">
          <h3 className="card-title"><GitCompareArrows size={15} /> Camera-to-Camera Transition Summary</h3>
          <span className="card-sub">{data.total_events} total observed cross-camera hops</span>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>From Camera</th>
                <th>To Camera</th>
                <th>Transitions</th>
                <th>Median Gap</th>
                <th>Min Gap</th>
                <th>Max Gap</th>
              </tr>
            </thead>
            <tbody>
              {data.matrix.filter((m) => m.count > 0).map((m) => (
                <tr key={`${m.from}-${m.to}`}>
                  <td style={{ fontWeight: 500 }}>{m.from}</td>
                  <td style={{ fontWeight: 500 }}>{m.to}</td>
                  <td className="mono">{m.count}</td>
                  <td className="mono">{m.median_gap_sec}s</td>
                  <td className="mono">{m.min_gap_sec}s</td>
                  <td className="mono">{m.max_gap_sec}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {!timelineMissing && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Global Identity Timeline Artifact</h3>
            <span className="card-sub">outputs/{run}/timeline.png</span>
          </div>
          <img
            src={`/api/asset?run=${encodeURIComponent(run)}&file=timeline.png`}
            alt="Timeline"
            onError={() => setTimelineMissing(true)}
            style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
          />
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Chronological Transition Events</h3>
          <select className="select" value={camFilter} onChange={(e) => { setCamFilter(e.target.value); setEvPage(0); }}>
            <option value="">All cameras</option>
            {data.cameras.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Global ID</th>
                <th>Route</th>
                <th>Exit → Entry Time</th>
                <th>Gap</th>
                <th>Local IDs</th>
                <th>Re-ID Score</th>
                <th>Tier</th>
              </tr>
            </thead>
            <tbody>
              {events.length === 0 ? (
                <tr>
                  <td colSpan={7}>
                    <div className="empty-state" style={{ padding: '24px 12px' }}>
                      <div>No transitions match this camera filter.</div>
                      {camFilter && (
                        <button className="btn btn-sm" onClick={() => { setCamFilter(''); setEvPage(0); }}>
                          <RotateCcw size={12} /> Show All Cameras
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                pagedEvents.map((e, idx) => (
                  <tr key={`${evPage}_${idx}`} className="clickable" onClick={() => onSelectGid(e.global_id)}>
                    <td><span className="badge mono" style={gidColorStyle(e.global_id)}>G{e.global_id}</span></td>
                    <td className="nowrap">
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        {e.from_camera} <ArrowRight size={12} /> {e.to_camera}
                      </span>
                    </td>
                    <td className="mono nowrap" style={{ fontSize: 11 }}>{fmtTime(e.from_end_sec)} → {fmtTime(e.to_start_sec)}</td>
                    <td className="mono nowrap">{e.gap_sec}s</td>
                    <td className="mono nowrap">L{e.from_local_id} → L{e.to_local_id}</td>
                    <td className="mono nowrap">{e.matching_score != null ? e.matching_score.toFixed(3) : '—'}</td>
                    <td><span className={`badge ${tierBadgeClass(e.confidence)}`}>{e.confidence}</span></td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        <Pagination
          total={events.length}
          page={evPage}
          pageSize={evPageSize}
          pageSizes={[10, 25, 50]}
          onPageChange={setEvPage}
          onPageSizeChange={setEvPageSize}
          unit="events"
        />
      </div>
    </div>
  );
}

export function MismatchesView({ run, onSelectGid }) {
  const [data, setData] = useState(null);
  const [pairPage, setPairPage] = useState(0);
  const [pairPageSize, setPairPageSize] = useState(6);
  const [purityPage, setPurityPage] = useState(0);
  const [purityPageSize, setPurityPageSize] = useState(10);
  const [fragPage, setFragPage] = useState(0);
  const [fragPageSize, setFragPageSize] = useState(10);

  useEffect(() => {
    setData(null);
    setPairPage(0);
    setPurityPage(0);
    setFragPage(0);
    fetch(`/api/mismatches?run=${encodeURIComponent(run)}`).then((r) => r.json()).then(setData);
  }, [run]);

  if (!data) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <GridCardsSkeleton cols={2} cards={4} height={120} />
        <TableSkeleton rows={6} />
      </div>
    );
  }

  const pagedPairs = (data.uncertain_pairs || []).slice(pairPage * pairPageSize, (pairPage + 1) * pairPageSize);
  const pagedPurity = (data.low_purity_tracklets || []).slice(purityPage * purityPageSize, (purityPage + 1) * purityPageSize);
  const pagedFrags = (data.fragmented_identities || []).slice(fragPage * fragPageSize, (fragPage + 1) * fragPageSize);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Flagged Uncertain Pairs <span className="kpi-icon-pill kpi-pill-amber"><AlertTriangle size={13} /></span></div>
          <div className="kpi-value">{data.n_uncertain_pairs}</div>
          <div className="kpi-hint">held unresolved instead of forced merge</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Low-Purity Tracklets (&lt;78%) <span className="kpi-icon-pill kpi-pill-violet"><Layers size={13} /></span></div>
          <div className="kpi-value">{data.low_purity_tracklets.length}</div>
          <div className="kpi-hint">potential intra-camera ID swaps / appearance drift</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Fragmented Same-Cam Clusters <span className="kpi-icon-pill kpi-pill-blue"><GitCompareArrows size={13} /></span></div>
          <div className="kpi-value">{data.fragmented_identities.length}</div>
          <div className="kpi-hint">global IDs with 3+ segments in one camera</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Uncertain / Blocked Cross-Camera Pair Review</h3>
          <span className="card-sub">Side-by-side crops of candidate pairs withheld by ambiguity or short-evidence safety gates</span>
        </div>
        {data.uncertain_pairs.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-icon"><ShieldCheck size={18} /></div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>Zero uncertain pairs in this run</div>
            <div className="card-sub">No ambiguous candidate pairs were flagged for manual review.</div>
          </div>
        ) : (
        <>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(390px, 1fr))', gap: 12 }}>
          {pagedPairs.map((p, idx) => {
            const ta = p.tracklet_a;
            const tb = p.tracklet_b;
            return (
              <div key={`${pairPage}_${idx}`} className="card-interactive" style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                  <span className="badge mono">score {p.score.toFixed(3)}</span>
                  <span className="badge badge-warn">{p.reason}</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: 10, alignItems: 'center' }}>
                  {[ta, tb].map((t, ti) => (
                    <React.Fragment key={t.tracklet_id}>
                      {ti === 1 && <div className="mono" style={{ color: 'var(--ink-muted)', fontSize: 12 }}>vs</div>}
                      <div style={{ cursor: 'pointer' }} onClick={() => onSelectGid(t.global_id)}>
                        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                          {t.sample_box ? (
                            <div style={{ width: 52, height: 84, flexShrink: 0 }}>
                              <ImageWithSkeleton
                                src={`/api/crop?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(t.camera)}&frame=${t.sample_frame}&x1=${t.sample_box[0]}&y1=${t.sample_box[1]}&x2=${t.sample_box[2]}&y2=${t.sample_box[3]}`}
                                alt={`tid ${t.tracklet_id}`}
                                style={{ width: 52, height: 84, objectFit: 'cover', borderRadius: 4, display: 'block' }}
                              />
                            </div>
                          ) : (
                            <div style={{ width: 52, height: 84, background: 'var(--surface-subtle)', borderRadius: 4 }} />
                          )}
                          <div style={{ fontSize: 11 }} className="mono">
                            <div><span className="badge mono" style={gidColorStyle(t.global_id)}>G{t.global_id}</span> #{t.tracklet_id}</div>
                            <div style={{ color: 'var(--ink-secondary)', marginTop: 3 }}>{t.camera.replace('_camera_', 'C')}</div>
                            <div style={{ color: 'var(--ink-muted)' }}>L{t.local_id} · n={t.n_obs} ({t.n_embeddings}e)</div>
                          </div>
                        </div>
                      </div>
                    </React.Fragment>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
        <Pagination
          total={data.uncertain_pairs.length}
          page={pairPage}
          pageSize={pairPageSize}
          pageSizes={[6, 12, 24]}
          onPageChange={setPairPage}
          onPageSizeChange={setPairPageSize}
          unit="pairs"
        />
        </>
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Lowest-Purity Tracklets (Upstream Switch Check)</h3>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Tracklet</th>
                <th>Global ID</th>
                <th>Camera</th>
                <th>Local ID</th>
                <th>Time</th>
                <th>Obs / Emb</th>
                <th>Purity</th>
                <th>Tier</th>
              </tr>
            </thead>
            <tbody>
              {pagedPurity.map((t) => (
                <tr key={t.tracklet_id} className="clickable" onClick={() => onSelectGid(t.global_id)}>
                  <td className="mono nowrap">#{t.tracklet_id}</td>
                  <td><span className="badge mono" style={gidColorStyle(t.global_id)}>G{t.global_id}</span></td>
                  <td className="nowrap">{t.camera}</td>
                  <td className="mono nowrap">L{t.local_id}</td>
                  <td className="mono nowrap">{fmtTime(t.start_sec)}–{fmtTime(t.end_sec)}</td>
                  <td className="mono nowrap">{t.n_obs} / {t.n_embeddings}</td>
                  <td className="mono nowrap">{(t.purity * 100).toFixed(1)}%</td>
                  <td><span className="badge">{t.confidence}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pagination
          total={data.low_purity_tracklets.length}
          page={purityPage}
          pageSize={purityPageSize}
          pageSizes={[10, 20, 40]}
          onPageChange={setPurityPage}
          onPageSizeChange={setPurityPageSize}
          unit="tracklets"
        />
      </div>

      {data.fragmented_identities?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Fragmented Same-Camera Clusters</h3>
            <span className="card-sub">Global IDs split into 3+ local segments within one camera</span>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Global ID</th>
                  <th>Camera</th>
                  <th>Segments</th>
                  <th>Total Obs</th>
                  <th>Tier</th>
                </tr>
              </thead>
              <tbody>
                {pagedFrags.map((f, idx) => (
                  <tr key={`${f.global_id}-${f.camera}-${idx}`} className="clickable" onClick={() => onSelectGid(f.global_id)}>
                    <td><span className="badge mono" style={gidColorStyle(f.global_id)}>G{f.global_id}</span></td>
                    <td>{f.camera}</td>
                    <td className="mono">{f.fragments}</td>
                    <td className="mono">{f.total_obs}</td>
                    <td><span className={`badge ${tierBadgeClass(f.confidence)}`}>{f.confidence}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination
            total={data.fragmented_identities.length}
            page={fragPage}
            pageSize={fragPageSize}
            pageSizes={[10, 20, 40]}
            onPageChange={setFragPage}
            onPageSizeChange={setFragPageSize}
            unit="clusters"
          />
        </div>
      )}
    </div>
  );
}

export function AnalyticsView({ run }) {
  const [data, setData] = useState(null);
  const [simMode, setSimMode] = useState('cross');

  useEffect(() => {
    setData(null);
    fetch(`/api/analytics?run=${encodeURIComponent(run)}`).then((r) => r.json()).then(setData);
  }, [run]);

  if (!data) return <AnalyticsSkeleton />;
  const m = data.metrics;
  const baseline = data.run_comparisons?.find((x) => x.run === 'first10');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Re-ID Similarity Distribution (similarity.npz)</h3>
            <div className="seg-control">
              <button type="button" className={`seg-btn ${simMode === 'cross' ? 'active' : ''}`} onClick={() => setSimMode('cross')}>Cross-Cam</button>
              <button type="button" className={`seg-btn ${simMode === 'intra' ? 'active' : ''}`} onClick={() => setSimMode('intra')}>Same-Cam</button>
            </div>
          </div>
          <SimilarityHistogramChart hist={data.similarity_histogram} mode={simMode} />
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Unique Active Identities Per Minute</h3>
            <span className="card-sub">Per-camera real traffic density</span>
          </div>
          <ActivityLineChart data={data.activity_per_minute} />
        </div>
      </div>

      <div className="grid-3">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Tracklet Quality Distribution</h3>
            <span className="badge badge-info mono">0.0 – 1.0</span>
          </div>
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.quality} color="var(--c-violet)" unit="tracklets" />
        </div>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Detection Confidence Distribution</h3>
            <span className="badge badge-info mono">0.0 – 1.0</span>
          </div>
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.confidence} color="var(--c-amber)" unit="tracklets" />
        </div>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Tracklet Purity Distribution</h3>
            <span className="badge badge-good mono">0.0 – 1.0</span>
          </div>
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.purity} color="var(--c-emerald)" unit="tracklets" />
        </div>
      </div>

      {data.run_comparisons?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Measured Run Accuracy Comparison (metrics.json)</h3>
            <span className="card-sub">Evaluated on held-out ground truth (metrics.json)</span>
          </div>
          <div className="table-wrap">
            <table className="table mono">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Tracklets</th>
                  <th>GIDs (Multi)</th>
                  <th>Identity Acc</th>
                  <th>Pooled IDF1</th>
                  <th>HOTA (AssA)</th>
                  <th>Cluster Purity</th>
                  <th>Det P / R</th>
                  <th>False / Missed</th>
                  <th>Rank-1</th>
                </tr>
              </thead>
              <tbody>
                {data.run_comparisons.map((r) => {
                  const accDeltaNum = baseline && r.run !== 'first10' && r.accuracy != null && baseline.accuracy != null
                    ? (r.accuracy - baseline.accuracy) * 100
                    : null;
                  const purDeltaNum = baseline && r.run !== 'first10' && r.cluster_purity != null && baseline.cluster_purity != null
                    ? (r.cluster_purity - baseline.cluster_purity) * 100
                    : null;
                  return (
                    <tr key={r.run}>
                      <td style={{ fontWeight: 600 }}>{r.run}</td>
                      <td>{r.n_tracklets}</td>
                      <td className="nowrap">{r.n_identities} ({r.multi_camera})</td>
                      <td className="nowrap">
                        {r.accuracy != null ? `${(r.accuracy * 100).toFixed(2)}%` : '—'}
                        {accDeltaNum != null && (
                          <span className={`badge ${accDeltaNum >= 0 ? 'badge-good' : 'badge-warn'}`} style={{ marginLeft: 6 }}>
                            {accDeltaNum >= 0 ? `+${accDeltaNum.toFixed(1)}%` : `${accDeltaNum.toFixed(1)}%`}
                          </span>
                        )}
                      </td>
                      <td>{r.idf1 != null ? `${(r.idf1 * 100).toFixed(2)}%` : '—'}</td>
                      <td className="nowrap">{r.hota != null ? `${(r.hota * 100).toFixed(1)}% (${(r.assa * 100).toFixed(1)}%)` : '—'}</td>
                      <td className="nowrap">
                        {r.cluster_purity != null ? `${(r.cluster_purity * 100).toFixed(2)}%` : '—'}
                        {purDeltaNum != null && (
                          <span className={`badge ${purDeltaNum >= 0 ? 'badge-good' : 'badge-warn'}`} style={{ marginLeft: 6 }}>
                            {purDeltaNum >= 0 ? `+${purDeltaNum.toFixed(1)}%` : `${purDeltaNum.toFixed(1)}%`}
                          </span>
                        )}
                      </td>
                      <td className="nowrap">{r.det_precision != null ? `${r.det_precision.toFixed(3)} / ${r.det_recall.toFixed(3)}` : '—'}</td>
                      <td className="nowrap">{r.false_matches != null ? `${r.false_matches} / ${r.missed_matches}` : '—'}</td>
                      <td>{r.reid_rank1 != null ? `${(r.reid_rank1 * 100).toFixed(1)}%` : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {m?.detection && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Per-Camera Detection & Tracking Breakdown ({run})</h3>
          </div>
          <div className="table-wrap">
            <table className="table mono">
              <thead>
                <tr>
                  <th>Camera</th>
                  <th>Det Precision</th>
                  <th>Det Recall</th>
                  <th>AP@0.5</th>
                  <th>TP / FP / FN</th>
                  <th>MOTA (Final)</th>
                  <th>IDSW (Final)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(m.detection).map(([cam, d]) => {
                  const trk = m.tracking?.final?.[cam] || {};
                  return (
                    <tr key={cam} style={{ fontWeight: cam === 'ALL' ? 600 : 400 }}>
                      <td>{cam}</td>
                      <td>{d.precision.toFixed(3)}</td>
                      <td>{d.recall.toFixed(3)}</td>
                      <td>{d.ap50.toFixed(3)}</td>
                      <td className="nowrap">{d.tp} / {d.fp} / {d.fn}</td>
                      <td>{trk.mota != null ? trk.mota.toFixed(3) : '—'}</td>
                      <td>{trk.idsw != null ? trk.idsw : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export function HistoryView({ runs, currentRun, loading, onSelectRun }) {
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(10);

  if (loading && (!runs || runs.length === 0)) return <TableSkeleton rows={5} />;
  const pagedRuns = runs.slice(page * pageSize, (page + 1) * pageSize);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-header">
          <h3 className="card-title"><Database size={15} /> Local Pipeline Runs Inventory</h3>
          <span className="card-sub">All saved runs discovered under outputs/</span>
        </div>
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Run Name</th>
                <th>Updated</th>
                <th>Cameras</th>
                <th>Tracklets</th>
                <th>Global IDs (Multi)</th>
                <th>Uncertain Pairs</th>
                <th>Disk Size</th>
                <th>Artifacts</th>
                <th style={{ textAlign: 'right' }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {pagedRuns.map((r) => (
                <tr key={r.name} className={r.name === currentRun ? 'selected' : ''}>
                  <td className="mono nowrap" style={{ fontWeight: 600 }}>{r.name}</td>
                  <td className="mono nowrap tnum">{r.updated_at}</td>
                  <td className="mono tnum">{r.cameras.length}</td>
                  <td className="mono tnum">{r.n_tracklets}</td>
                  <td className="mono nowrap tnum">{r.n_identities} ({r.n_identities_multi_camera})</td>
                  <td className="mono tnum">{r.n_uncertain_pairs}</td>
                  <td className="mono nowrap tnum">{r.disk_mb} MB</td>
                  <td>
                    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
                      {r.has_metrics && <span className="badge badge-info">metrics</span>}
                      {r.gallery_count > 0 && <span className="badge">{r.gallery_count} gallery</span>}
                      {r.has_annotated_videos && <span className="badge">annotated mp4</span>}
                      {r.has_mosaic && <span className="badge">mosaic</span>}
                      {!r.has_metrics && !(r.gallery_count > 0) && !r.has_annotated_videos && !r.has_mosaic && (
                        <span style={{ color: 'var(--ink-muted)' }}>—</span>
                      )}
                    </div>
                  </td>
                  <td className="nowrap" style={{ textAlign: 'right' }}>
                    <button
                      className={`btn btn-sm ${r.name === currentRun ? 'btn-primary' : ''}`}
                      onClick={() => onSelectRun(r.name)}
                    >
                      {r.name === currentRun ? <><Check size={12} /> Active</> : 'Load Run'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pagination
          total={runs.length}
          page={page}
          pageSize={pageSize}
          pageSizes={[10, 25, 50]}
          onPageChange={setPage}
          onPageSizeChange={setPageSize}
          unit="runs"
        />
      </div>
    </div>
  );
}

export function SystemView({ datasetState }) {
  const [sys, setSys] = useState(null);
  const [runsPage, setRunsPage] = useState(0);
  const [runsPageSize, setRunsPageSize] = useState(8);
  const [epochPage, setEpochPage] = useState(0);
  const [epochPageSize, setEpochPageSize] = useState(10);

  useEffect(() => {
    const load = () => fetch('/api/system').then((r) => r.json()).then(setSys);
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, []);

  if (!sys) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <OverviewSkeleton />
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">CPU Load <span className="kpi-icon-pill kpi-pill-blue"><Cpu size={13} /></span></div>
          <div className="kpi-value">{sys.cpu.percent}%</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.cpu.percent)}%`, background: sys.cpu.percent >= 80 ? 'var(--c-amber)' : 'var(--c-teal)' }} />
          </div>
          <div className="kpi-hint">{sys.cpu.cores_physical} physical / {sys.cpu.cores_logical} logical cores</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Memory Usage <span className="kpi-icon-pill kpi-pill-violet"><Activity size={13} /></span></div>
          <div className="kpi-value">{sys.memory.used_gb} GB</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.memory.percent)}%`, background: sys.memory.percent >= 85 ? 'var(--c-amber)' : 'var(--c-violet)' }} />
          </div>
          <div className="kpi-hint">of {sys.memory.total_gb} GB ({sys.memory.percent}%)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Disk Availability <span className="kpi-icon-pill kpi-pill-emerald"><HardDrive size={13} /></span></div>
          <div className="kpi-value">{sys.disk.free_gb} GB</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.disk.percent)}%`, background: sys.disk.percent >= 90 ? 'var(--c-rose)' : 'var(--c-emerald)' }} />
          </div>
          <div className="kpi-hint">
            {sys.disk.used_gb} / {sys.disk.total_gb} GB used ({sys.disk.percent}%)
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Accelerator <span className="kpi-icon-pill kpi-pill-teal"><ShieldCheck size={13} /></span></div>
          <div className="kpi-value" style={{ fontSize: 22 }}>
            {sys.accelerator.cuda_available ? 'CUDA' : sys.accelerator.mps_available ? 'Apple MPS' : 'CPU'}
          </div>
          <div className="kpi-hint mono">PyTorch {sys.accelerator.torch_version}</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">CPU Core Utilization</h3>
            <span className="card-sub">Live 3s refresh via psutil</span>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
            {sys.cpu.per_core.map((v, i) => {
              const barColor = v >= 80 ? 'var(--c-amber)' : v >= 45 ? 'var(--c-violet)' : 'var(--c-teal)';
              return (
                <div key={i} style={{ display: 'grid', gridTemplateColumns: '64px 1fr 48px', gap: 10, alignItems: 'center' }}>
                  <span className="mono" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>Core {i}</span>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${v}%`, background: barColor }} />
                  </div>
                  <span className="mono" style={{ fontSize: 11, textAlign: 'right' }}>{v.toFixed(0)}%</span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Active Pipeline Configuration (configs/default.yaml)</h3>
          </div>
          <div className="table-wrap">
            <table className="table mono" style={{ fontSize: 12 }}>
              <tbody>
                {Object.entries(sys.pipeline_config).map(([k, v]) => (
                  <tr key={k}>
                    <td style={{ color: 'var(--ink-muted)' }}>{k}</td>
                    <td className="nowrap" style={{ fontWeight: 600 }}>{String(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header"><h3 className="card-title">Local Model Weights</h3></div>
          <div className="table-wrap">
            <table className="table mono">
              <thead>
                <tr><th>File</th><th>Path</th><th>Size</th></tr>
              </thead>
              <tbody>
                {sys.models.map((m) => (
                  <tr key={m.path}>
                    <td className="nowrap" style={{ fontWeight: 600 }}>{m.name}</td>
                    <td style={{ color: 'var(--ink-muted)' }}>{m.path}</td>
                    <td className="nowrap">{m.size_mb} MB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header"><h3 className="card-title">Run Storage & Cache Audit</h3></div>
          <div className="table-wrap">
            <table className="table mono">
              <thead>
                <tr><th>Run</th><th>Model</th><th>Device</th><th>Total</th><th>Cache</th></tr>
              </thead>
              <tbody>
                {sys.runs.slice(runsPage * runsPageSize, (runsPage + 1) * runsPageSize).map((r) => (
                  <tr key={r.run}>
                    <td className="nowrap" style={{ fontWeight: 600 }}>{r.run}</td>
                    <td className="nowrap">
                      <div>{r.reid_model}</div>
                      <div style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>{r.feature_mode}</div>
                    </td>
                    <td className="nowrap">{r.device}</td>
                    <td className="nowrap">{r.disk_mb >= 1024 ? `${(r.disk_mb / 1024).toFixed(2)} GB` : `${r.disk_mb} MB`}</td>
                    <td className="nowrap">
                      <span className="badge mono">{r.cache_mb} MB · {r.cached_cameras} pkls</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination
            compact
            total={sys.runs.length}
            page={runsPage}
            pageSize={runsPageSize}
            pageSizes={[8, 15, 30]}
            onPageChange={setRunsPage}
            onPageSizeChange={setRunsPageSize}
            unit="runs"
          />
        </div>
      </div>

      {datasetState?.training_history?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Re-ID Fine-Tuning Epoch History</h3>
            <span className="card-sub tnum">
              best epoch {datasetState.training_summary?.best_epoch ?? '—'} · val mAP{' '}
              {datasetState.training_summary?.best_val?.proto_mAP != null
                ? `${(datasetState.training_summary.best_val.proto_mAP * 100).toFixed(1)}%`
                : '—'}
            </span>
          </div>
          <div className="table-wrap">
            <table className="table mono" style={{ fontSize: 12 }}>
              <thead>
                <tr><th>Epoch</th><th>Loss</th><th>Crop R1</th><th>Crop mAP</th><th>Proto R1</th><th>Proto mAP</th></tr>
              </thead>
              <tbody>
                {datasetState.training_history
                  .slice(epochPage * epochPageSize, (epochPage + 1) * epochPageSize)
                  .map((h) => (
                  <tr key={h.epoch} className={h.epoch === datasetState.training_summary?.best_epoch ? 'selected' : ''}>
                    <td style={{ fontWeight: 600 }}>{h.epoch}</td>
                    <td>{h.loss != null ? Number(h.loss).toFixed(4) : '—'}</td>
                    <td>{h.crop_rank1 != null ? `${(h.crop_rank1 * 100).toFixed(1)}%` : '—'}</td>
                    <td>{h.crop_mAP != null ? `${(h.crop_mAP * 100).toFixed(1)}%` : '—'}</td>
                    <td>{h.proto_rank1 != null ? `${(h.proto_rank1 * 100).toFixed(1)}%` : '—'}</td>
                    <td style={{ fontWeight: 600 }}>{h.proto_mAP != null ? `${(h.proto_mAP * 100).toFixed(1)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination
            total={datasetState.training_history.length}
            page={epochPage}
            pageSize={epochPageSize}
            pageSizes={[10, 25, 50]}
            onPageChange={setEpochPage}
            onPageSizeChange={setEpochPageSize}
            unit="epochs"
          />
        </div>
      )}
    </div>
  );
}
