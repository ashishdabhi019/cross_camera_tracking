import React, { useEffect, useState } from 'react';
import {
  Activity, AlertTriangle, ArrowRight, Check, Cpu, Database, Eye, Flag,
  GitCompareArrows, HardDrive, Layers, RotateCcw, Search, ShieldCheck, Users, X,
} from 'lucide-react';
import { ActivityLineChart, SimilarityHistogramChart, SimpleBarHistogram } from './Charts.jsx';
import {
  AnalyticsSkeleton, GridCardsSkeleton, ImageWithSkeleton,
  OverviewSkeleton, SplitSkeleton, TableSkeleton,
} from './Skeletons.jsx';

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
  confirmed: '#059669',
  probable: '#2563eb',
  uncertain: '#d97706',
  rejected: '#dc2626',
  single: '#71717a',
  orphan: '#d4d4d8',
};

export function OverviewView({ run, overview, loading, onNavigate, onSelectGid }) {
  if (loading || !overview) return <OverviewSkeleton />;
  const s = overview.summary || {};
  const tiers = s.confidence_tiers || {};
  const totalT = Math.max(Object.values(tiers).reduce((a, b) => a + b, 0), 1);
  const mIdent = overview.metrics?.identity?.final;
  const mCluster = overview.metrics?.tracklet_level?.cluster;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Global Identities <span className="kpi-icon-pill"><Users size={13} /></span></div>
          <div className="kpi-value">{s.n_identities ?? 0}</div>
          <div className="kpi-hint">{s.n_identities_multi_camera ?? 0} cross-camera matched</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Tracklets <span className="kpi-icon-pill"><Layers size={13} /></span></div>
          <div className="kpi-value">{s.n_tracklets ?? 0}</div>
          <div className="kpi-hint">{s.n_orphan_tracklets ?? 0} low-embedding orphans</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Total Detections <span className="kpi-icon-pill"><Eye size={13} /></span></div>
          <div className="kpi-value">{(overview.total_detections || 0).toLocaleString()}</div>
          <div className="kpi-hint">mean quality {overview.mean_quality} · purity {(overview.mean_purity * 100).toFixed(1)}%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Uncertain Warnings <span className="kpi-icon-pill"><AlertTriangle size={13} /></span></div>
          <div className="kpi-value">{s.n_uncertain_pairs ?? 0}</div>
          <div className="kpi-hint">ambiguous / short pairs held back</div>
        </div>
        {mIdent && (
          <div className="kpi-card">
            <div className="kpi-label">Measured Accuracy <span className="kpi-icon-pill"><ShieldCheck size={13} /></span></div>
            <div className="kpi-value">{(mIdent.accuracy * 100).toFixed(1)}%</div>
            <div className="kpi-hint mono">
              IDF1 {(mIdent.idf1 * 100).toFixed(1)}% · HOTA {((mIdent.hota || 0) * 100).toFixed(1)}% · Pur {mCluster ? (mCluster.purity * 100).toFixed(1) : '-'}%
            </div>
          </div>
        )}
      </div>

      {Object.keys(tiers).length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Identity Matching Confidence Distribution</h3>
            <span className="card-sub">Click any tier to filter Global Person Identities</span>
          </div>
          <div className="tier-bar" style={{ marginBottom: 12 }}>
            {TIER_ORDER.map((k) => {
              const cnt = tiers[k] || 0;
              if (!cnt) return null;
              return (
                <div
                  key={k}
                  title={`${k}: ${cnt}`}
                  style={{ width: `${(cnt / totalT) * 100}%`, background: TIER_SHADES[k], cursor: 'pointer' }}
                  onClick={() => onNavigate('identities', { confidence: k })}
                />
              );
            })}
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {TIER_ORDER.map((k) => (
              <button key={k} className="btn btn-sm" onClick={() => onNavigate('identities', { confidence: k })}>
                <span style={{ width: 9, height: 9, borderRadius: 99, background: TIER_SHADES[k], display: 'inline-block' }} />
                <span style={{ textTransform: 'capitalize' }}>{k}</span>
                <span className="mono">{tiers[k] || 0}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Camera Feeds & Outputs ({(overview.cameras || []).length})</h3>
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
          {(overview.top_identities || []).slice(0, 8).map((id) => (
            <div key={id.global_id} className="card-interactive" style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 10, cursor: 'pointer' }} onClick={() => onSelectGid(id.global_id)}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8 }}>
                <span className="badge badge-solid mono">G{id.global_id}</span>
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
      </div>
    </div>
  );
}

export function IdentitiesView({ run, cameras, initialFilter, selectedGid, onSelectGid }) {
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
  const [savedFlash, setSavedFlash] = useState(false);
  const [cropModal, setCropModal] = useState(null);

  useEffect(() => {
    if (!cropModal) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setCropModal(null); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [cropModal]);

  useEffect(() => {
    if (initialFilter?.confidence !== undefined) setConfidence(initialFilter.confidence);
    if (initialFilter?.multiOnly !== undefined) setMultiOnly(initialFilter.multiOnly);
  }, [initialFilter]);

  const loadList = () => {
    const url = `/api/identities?run=${encodeURIComponent(run)}&q=${encodeURIComponent(q)}&multi_only=${multiOnly ? '1' : '0'}&confidence=${encodeURIComponent(confidence)}&camera=${encodeURIComponent(camera)}&sort=${sortBy}&limit=120`;
    fetch(url).then((r) => r.json()).then((d) => {
      setListData(d);
      if (!selectedGid && d.items?.length) onSelectGid(d.items[0].global_id);
    });
  };

  useEffect(() => {
    setListData(null);
    loadList();
  }, [run, q, multiOnly, confidence, camera, sortBy]);

  useEffect(() => {
    if (!selectedGid) return;
    setDetailLoading(true);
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
      await fetch(`/api/identities/review?run=${encodeURIComponent(run)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ global_id: detail.identity.global_id, status, note }),
      });
      loadList();
      const d = await fetch(`/api/identity?run=${encodeURIComponent(run)}&gid=${detail.identity.global_id}`).then((r) => r.json());
      setDetail(d);
      setSavedFlash(true);
      setTimeout(() => setSavedFlash(false), 2200);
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
        <div className="split-layout">
          <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
            <div className="table-wrap" style={{ maxHeight: 760 }}>
              <table className="table">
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
                  {listData.items.map((it) => (
                    <tr
                      key={it.global_id}
                      className={`clickable ${selectedGid === it.global_id ? 'selected' : ''}`}
                      onClick={() => onSelectGid(it.global_id)}
                    >
                      <td><span className="badge badge-solid mono">G{it.global_id}</span></td>
                      <td>
                        <div className="mono nowrap" style={{ fontSize: 11 }}>{it.camera_count} cams</div>
                        <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{it.cameras.map((c) => c.replace('_camera_', 'C')).join(', ')}</div>
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>
                        {Object.entries(it.local_ids || {}).map(([c, ls]) => `${c.slice(0, 4)}:${ls.slice(0, 3).join(',')}`).join(' | ')}
                      </td>
                      <td><span className={`badge ${tierBadgeClass(it.confidence)}`}>{it.confidence}</span></td>
                      <td className="mono">{it.detection_count}</td>
                      <td>{it.review ? <span className="badge badge-outline">{it.review.status}</span> : <span className="card-sub">—</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card" style={{ position: 'sticky', top: 72 }}>
            {detailLoading || !idInfo ? (
              <TableSkeleton rows={6} />
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 10 }}>
                  <div>
                    <h2 style={{ margin: 0, fontSize: 20, letterSpacing: '-0.02em' }} className="mono">
                      Global ID G{idInfo.global_id}
                    </h2>
                    <div className="card-sub mono" style={{ marginTop: 3 }}>
                      {idInfo.camera_count} cameras · {idInfo.tracklet_count} tracklets · {idInfo.detection_count} detections · {fmtTime(idInfo.first_sec)} – {fmtTime(idInfo.last_sec)}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <span className={`badge ${tierBadgeClass(idInfo.confidence) || 'badge-solid'}`}>{idInfo.confidence}</span>
                    <span className="badge mono">pur {(idInfo.mean_purity * 100).toFixed(1)}%</span>
                    <span className="badge mono">q {idInfo.mean_quality.toFixed(2)}</span>
                  </div>
                </div>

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
                        {(detail.tracklets || []).map((t) => (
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
                                    background: val != null && val >= 0.46 ? '#ecfdf5' : val != null && val >= 0.35 ? '#fffbeb' : undefined,
                                    color: val != null && val >= 0.46 ? '#065f46' : undefined,
                                    fontWeight: val != null && val >= 0.46 ? 600 : 400,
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

                <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12 }}>
                  <div className="card-sub" style={{ marginBottom: 8 }}>Operator Review (Saved to local review_log.json)</div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                    <input className="input" style={{ flex: 1, minWidth: 180 }} placeholder="Add operator verification note..." value={note} onChange={(e) => setNote(e.target.value)} />
                    <button className="btn btn-primary" disabled={saving} onClick={() => submitReview('verified')}>
                      <Check size={13} /> Verify Identity
                    </button>
                    <button className="btn" disabled={saving} onClick={() => submitReview('flagged_mismatch')}>
                      <Flag size={13} /> Flag Mismatch
                    </button>
                  </div>
                  {detail.review && (
                    <div className="card-sub mono" style={{ marginTop: 6, display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span>Last saved: {detail.review.status} at {detail.review.updated_at}</span>
                      {savedFlash && <span className="badge badge-good">Saved</span>}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {cropModal && (
        <div className="modal-backdrop" onClick={() => setCropModal(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title mono">
                Global ID G{cropModal.gid} · {cropModal.snap.camera} · Frame {cropModal.snap.frame} (L{cropModal.snap.local_id})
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

  useEffect(() => {
    setData(null);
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

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Global Identity Timeline Artifact</h3>
          <span className="card-sub">outputs/{run}/timeline.png</span>
        </div>
        <img
          src={`/api/asset?run=${encodeURIComponent(run)}&file=timeline.png`}
          alt="Timeline"
          style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
        />
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Chronological Transition Events</h3>
          <select className="select" value={camFilter} onChange={(e) => setCamFilter(e.target.value)}>
            <option value="">All cameras</option>
            {data.cameras.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="table-wrap" style={{ maxHeight: 480 }}>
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
                        <button className="btn btn-sm" onClick={() => setCamFilter('')}>
                          <RotateCcw size={12} /> Show All Cameras
                        </button>
                      )}
                    </div>
                  </td>
                </tr>
              ) : (
                events.map((e, idx) => (
                  <tr key={idx} className="clickable" onClick={() => onSelectGid(e.global_id)}>
                    <td><span className="badge badge-solid mono">G{e.global_id}</span></td>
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
      </div>
    </div>
  );
}

export function MismatchesView({ run, onSelectGid }) {
  const [data, setData] = useState(null);

  useEffect(() => {
    setData(null);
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

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Flagged Uncertain Pairs <span className="kpi-icon-pill"><AlertTriangle size={13} /></span></div>
          <div className="kpi-value">{data.n_uncertain_pairs}</div>
          <div className="kpi-hint">held unresolved instead of forced merge</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Low-Purity Tracklets (&lt;78%) <span className="kpi-icon-pill"><Layers size={13} /></span></div>
          <div className="kpi-value">{data.low_purity_tracklets.length}</div>
          <div className="kpi-hint">potential intra-camera ID swaps / appearance drift</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Fragmented Same-Cam Clusters <span className="kpi-icon-pill"><GitCompareArrows size={13} /></span></div>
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
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(410px, 1fr))', gap: 12 }}>
          {data.uncertain_pairs.slice(0, 40).map((p, idx) => {
            const ta = p.tracklet_a;
            const tb = p.tracklet_b;
            return (
              <div key={idx} className="card-interactive" style={{ border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)', padding: 12 }}>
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
                            <div style={{ width: 52, height: 84, background: '#f4f4f5', borderRadius: 4 }} />
                          )}
                          <div style={{ fontSize: 11 }} className="mono">
                            <div><span className="badge badge-solid">G{t.global_id}</span> #{t.tracklet_id}</div>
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
        )}
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Lowest-Purity Tracklets (Upstream Switch Check)</h3>
        </div>
        <div className="table-wrap" style={{ maxHeight: 380 }}>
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
              {data.low_purity_tracklets.map((t) => (
                <tr key={t.tracklet_id} className="clickable" onClick={() => onSelectGid(t.global_id)}>
                  <td className="mono nowrap">#{t.tracklet_id}</td>
                  <td><span className="badge badge-solid mono">G{t.global_id}</span></td>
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
      </div>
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
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.quality} color="#2563eb" unit="tracklets" />
        </div>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Detection Confidence Distribution</h3>
            <span className="badge badge-good mono">0.0 – 1.0</span>
          </div>
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.confidence} color="#0d9488" unit="tracklets" />
        </div>
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Tracklet Purity Distribution</h3>
            <span className="badge badge-good mono">0.0 – 1.0</span>
          </div>
          <SimpleBarHistogram labels={data.quality_bins.labels} values={data.quality_bins.purity} color="#059669" unit="tracklets" />
        </div>
      </div>

      {data.run_comparisons?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Measured Run Accuracy Comparison (metrics.json)</h3>
            <span className="card-sub">Evaluated on test_boxes ground truth split</span>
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
                  const accDelta = baseline && r.run !== 'first10' && r.accuracy != null && baseline.accuracy != null
                    ? ((r.accuracy - baseline.accuracy) * 100).toFixed(1)
                    : null;
                  const purDelta = baseline && r.run !== 'first10' && r.cluster_purity != null && baseline.cluster_purity != null
                    ? ((r.cluster_purity - baseline.cluster_purity) * 100).toFixed(1)
                    : null;
                  return (
                    <tr key={r.run}>
                      <td style={{ fontWeight: 600 }}>{r.run}</td>
                      <td>{r.n_tracklets}</td>
                      <td className="nowrap">{r.n_identities} ({r.multi_camera})</td>
                      <td className="nowrap">
                        {r.accuracy != null ? `${(r.accuracy * 100).toFixed(2)}%` : '—'}
                        {accDelta && <span className="badge badge-good" style={{ marginLeft: 6 }}>+{accDelta}%</span>}
                      </td>
                      <td>{r.idf1 != null ? `${(r.idf1 * 100).toFixed(2)}%` : '—'}</td>
                      <td className="nowrap">{r.hota != null ? `${(r.hota * 100).toFixed(1)}% (${(r.assa * 100).toFixed(1)}%)` : '—'}</td>
                      <td className="nowrap">
                        {r.cluster_purity != null ? `${(r.cluster_purity * 100).toFixed(2)}%` : '—'}
                        {purDelta && <span className="badge badge-good" style={{ marginLeft: 6 }}>+{purDelta}%</span>}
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
  if (loading && (!runs || runs.length === 0)) return <TableSkeleton rows={5} />;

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
                <th></th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.name} className={r.name === currentRun ? 'selected' : ''}>
                  <td className="mono nowrap" style={{ fontWeight: 600 }}>{r.name}</td>
                  <td className="mono nowrap">{r.updated_at}</td>
                  <td className="mono">{r.cameras.length}</td>
                  <td className="mono">{r.n_tracklets}</td>
                  <td className="mono nowrap">{r.n_identities} ({r.n_identities_multi_camera})</td>
                  <td className="mono">{r.n_uncertain_pairs}</td>
                  <td className="mono nowrap">{r.disk_mb} MB</td>
                  <td style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                    {r.has_metrics && <span className="badge badge-info">metrics</span>}
                    {r.gallery_count > 0 && <span className="badge">{r.gallery_count} gallery</span>}
                    {r.has_annotated_videos && <span className="badge">annotated mp4</span>}
                    {r.has_mosaic && <span className="badge">mosaic</span>}
                  </td>
                  <td>
                    <button
                      className={`btn btn-sm ${r.name === currentRun ? 'btn-primary' : ''}`}
                      onClick={() => onSelectRun(r.name)}
                    >
                      {r.name === currentRun ? 'Active' : 'Load Run'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export function SystemView() {
  const [sys, setSys] = useState(null);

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
          <div className="kpi-label">CPU Load <span className="kpi-icon-pill"><Cpu size={13} /></span></div>
          <div className="kpi-value">{sys.cpu.percent}%</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.cpu.percent)}%`, background: sys.cpu.percent >= 80 ? '#d97706' : '#18181b' }} />
          </div>
          <div className="kpi-hint">{sys.cpu.cores_physical} physical / {sys.cpu.cores_logical} logical cores</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Memory Usage <span className="kpi-icon-pill"><Activity size={13} /></span></div>
          <div className="kpi-value">{sys.memory.used_gb} GB</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.memory.percent)}%`, background: sys.memory.percent >= 85 ? '#d97706' : '#2563eb' }} />
          </div>
          <div className="kpi-hint">of {sys.memory.total_gb} GB ({sys.memory.percent}%)</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Disk Availability <span className="kpi-icon-pill"><HardDrive size={13} /></span></div>
          <div className="kpi-value">{sys.disk.free_gb} GB</div>
          <div className="progress-track" style={{ marginTop: 8 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, sys.disk.percent)}%`, background: sys.disk.percent >= 90 ? '#dc2626' : '#059669' }} />
          </div>
          <div className="kpi-hint">
            {sys.disk.used_gb} / {sys.disk.total_gb} GB used ({sys.disk.percent}%)
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Accelerator <span className="kpi-icon-pill"><ShieldCheck size={13} /></span></div>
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
              const barColor = v >= 80 ? '#d97706' : v >= 45 ? '#2563eb' : '#18181b';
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
                {sys.runs.map((r) => (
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
        </div>
      </div>
    </div>
  );
}
