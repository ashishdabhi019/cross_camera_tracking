import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera, Download, Eye, Film, LayoutGrid, Pause, Play,
  RotateCcw, Search, SkipBack, SkipForward, SlidersHorizontal, X,
} from 'lucide-react';
import { GridCardsSkeleton, ImageWithSkeleton, TableSkeleton } from './Skeletons.jsx';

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

export function LiveMonitoringView({ run, camerasData, loading, onSelectGid }) {
  const cameras = camerasData?.cameras || [];
  const [selectedCam, setSelectedCam] = useState(null);
  const [liveMode, setLiveMode] = useState(false);
  const [annotate, setAnnotate] = useState(true);
  const [gidFilter, setGidFilter] = useState('');
  const [frameMap, setFrameMap] = useState({});
  const [frameDets, setFrameDets] = useState(null);

  useEffect(() => {
    if (cameras.length > 0) {
      const init = {};
      cameras.forEach((c) => {
        init[c.camera] = c.sample_frame || 0;
      });
      setFrameMap(init);
      if (!selectedCam || !cameras.some((c) => c.camera === selectedCam)) {
        setSelectedCam(cameras[0].camera);
      }
    }
  }, [run, cameras]);

  const activeCamObj = useMemo(
    () => cameras.find((c) => c.camera === selectedCam) || cameras[0],
    [cameras, selectedCam]
  );

  const curFrame = activeCamObj ? (frameMap[activeCamObj.camera] ?? activeCamObj.sample_frame ?? 0) : 0;

  useEffect(() => {
    if (!activeCamObj) return;
    fetch(`/api/frame_detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(activeCamObj.camera)}&frame=${curFrame}`)
      .then((r) => r.json())
      .then(setFrameDets)
      .catch(() => setFrameDets(null));
  }, [run, activeCamObj, curFrame]);

  if (loading || !camerasData) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <GridCardsSkeleton cols={2} cards={4} height={240} />
        <TableSkeleton rows={5} />
      </div>
    );
  }

  if (cameras.length === 0) {
    return <div className="card">No camera outputs found for this run.</div>;
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card" style={{ padding: '12px 18px', display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <button className={`btn ${liveMode ? 'btn-primary' : ''}`} onClick={() => setLiveMode((v) => !v)}>
            {liveMode ? <Pause size={14} /> : <Play size={14} />}
            {liveMode ? 'Pause Multi-Stream' : 'Play Live MJPEG Streams'}
          </button>
          <button className={`btn ${annotate ? 'btn-primary' : ''}`} onClick={() => setAnnotate((v) => !v)}>
            <SlidersHorizontal size={14} />
            Boxes {annotate ? 'On' : 'Off'}
          </button>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="card-sub">Filter Global ID:</span>
          <input
            className="input mono"
            style={{ width: 110 }}
            placeholder="e.g. 26"
            value={gidFilter}
            onChange={(e) => setGidFilter(e.target.value.replace(/[^0-9]/g, ''))}
          />
          {gidFilter && (
            <button className="btn btn-sm" onClick={() => setGidFilter('')}>
              <X size={13} /> Clear
            </button>
          )}
        </div>
      </div>

      <div className="grid-2">
        {cameras.map((c) => {
          const fr = frameMap[c.camera] ?? c.sample_frame ?? 0;
          const qs = `run=${encodeURIComponent(run)}&camera=${encodeURIComponent(c.camera)}&annotate=${annotate ? '1' : '0'}&gid=${encodeURIComponent(gidFilter)}`;
          const srcUrl = liveMode
            ? `/api/stream?${qs}&start=${fr}&stride=${Math.max(2, (c.stride || 1) * 2)}&fps=5&width=720`
            : `/api/frame?${qs}&frame=${fr}&width=720`;
          const isSel = activeCamObj?.camera === c.camera;
          return (
            <div
              key={c.camera}
              className="card card-interactive"
              style={{
                padding: 14,
                borderColor: isSel ? '#18181b' : 'var(--border)',
                boxShadow: isSel ? '0 0 0 1.5px var(--ink), 0 6px 16px rgba(9,9,11,0.06)' : undefined,
                cursor: 'pointer',
              }}
              onClick={() => setSelectedCam(c.camera)}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  {liveMode ? <span className="run-dot" /> : <Camera size={14} />}
                  <strong style={{ fontSize: 13 }}>{c.camera}</strong>
                  {isSel && <span className="badge badge-solid">Inspecting</span>}
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  <span className="badge mono">{c.fps} fps</span>
                  <span className="badge mono">{c.unique_global_ids} GIDs</span>
                </div>
              </div>
              <div className="video-stage">
                {c.has_source_video ? (
                  liveMode ? (
                    <img src={srcUrl} alt={c.camera} style={{ maxHeight: 280 }} />
                  ) : (
                    <ImageWithSkeleton src={srcUrl} alt={c.camera} style={{ width: '100%', height: 260, objectFit: 'contain', display: 'block' }} />
                  )
                ) : (
                  <div style={{ padding: 48, textAlign: 'center', color: '#a1a1aa' }}>Source video unavailable on disk</div>
                )}
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 10, gap: 10 }} onClick={(e) => e.stopPropagation()}>
                <input
                  type="range"
                  className="range-slider"
                  min={0}
                  max={Math.max(c.n_frames - 1, 1)}
                  value={fr}
                  onChange={(e) => setFrameMap((m) => ({ ...m, [c.camera]: Number(e.target.value) }))}
                  style={{ flex: 1 }}
                />
                <span className="mono nowrap" style={{ fontSize: 11, color: 'var(--ink-secondary)', minWidth: 96, textAlign: 'right' }}>
                  f {fr} ({fmtTime(fr / Math.max(c.fps, 1))})
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {activeCamObj && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Active Detections in {activeCamObj.camera}</h3>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span className="card-sub mono">
                Frame {frameDets?.matched_frame ?? curFrame} ({fmtTime(frameDets?.time_sec)}) — {(frameDets?.detections || []).length} detections
              </span>
              <button
                className="btn btn-sm"
                onClick={() => setFrameMap((m) => ({ ...m, [activeCamObj.camera]: Math.max(0, (m[activeCamObj.camera] ?? curFrame) - 10) }))}
              >
                -10f
              </button>
              <button
                className="btn btn-sm"
                onClick={() => setFrameMap((m) => ({ ...m, [activeCamObj.camera]: Math.min(Math.max(activeCamObj.n_frames - 1, 1), (m[activeCamObj.camera] ?? curFrame) + 10) }))}
              >
                +10f
              </button>
            </div>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Global ID</th>
                  <th>Local ID</th>
                  <th>Tracklet</th>
                  <th>Det Conf</th>
                  <th>Match Tier</th>
                  <th>Tracklet Purity</th>
                  <th>Bounding Box</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {(frameDets?.detections || []).length === 0 ? (
                  <tr>
                    <td colSpan={8} className="card-sub">No detections at this frame. Scrub slider to inspect active frames.</td>
                  </tr>
                ) : (
                  frameDets.detections.map((d) => (
                    <tr key={`${d.tracklet_id}-${d.local_id}`} className="clickable" onClick={() => onSelectGid(d.global_id)}>
                      <td><span className="badge badge-solid mono">G{d.global_id}</span></td>
                      <td className="mono">L{d.local_id}</td>
                      <td className="mono">#{d.tracklet_id}</td>
                      <td className="mono">{d.conf.toFixed(3)}</td>
                      <td><span className={`badge ${tierBadgeClass(d.confidence)}`}>{d.confidence || '-'}</span></td>
                      <td className="mono">{(d.purity * 100).toFixed(1)}%</td>
                      <td className="mono nowrap" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>[{d.box.join(', ')}]</td>
                      <td style={{ textAlign: 'right' }}>
                        <button className="btn btn-sm" onClick={(e) => { e.stopPropagation(); onSelectGid(d.global_id); }}>
                          <Eye size={13} /> Inspect
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export function VideoViewerView({ run, onSelectGid }) {
  const [videos, setVideos] = useState(null);
  const [selectedId, setSelectedId] = useState('');
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [annotate, setAnnotate] = useState(true);
  const [gidFilter, setGidFilter] = useState('');
  const [frame, setFrame] = useState(0);
  const [dets, setDets] = useState(null);
  const timerRef = useRef(null);

  useEffect(() => {
    setVideos(null);
    fetch(`/api/videos?run=${encodeURIComponent(run)}`)
      .then((r) => r.json())
      .then((d) => {
        const list = d.videos || [];
        setVideos(list);
        const preferred = list.find((v) => v.kind === 'source_with_overlay') || list[0];
        if (preferred) {
          setSelectedId(preferred.id);
          setFrame(0);
          setPlaying(false);
        }
      });
  }, [run]);

  const vid = useMemo(() => (videos || []).find((v) => v.id === selectedId) || (videos || [])[0], [videos, selectedId]);
  const maxFrame = Math.max((vid?.n_frames || 7500) - 1, 1);
  const stride = Math.max(vid?.stride || 1, 1);

  useEffect(() => {
    if (!vid || vid.camera === 'mosaic') return undefined;
    const onKeyDown = (e) => {
      const tag = e.target?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.code === 'Space') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        setPlaying(false);
        setFrame((f) => Math.min(maxFrame, f + stride * 2));
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        setPlaying(false);
        setFrame((f) => Math.max(0, f - stride * 2));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [vid, maxFrame, stride]);

  useEffect(() => {
    if (!playing || !vid || vid.camera === 'mosaic') return undefined;
    const stepMs = Math.max(60, Math.round(160 / speed));
    timerRef.current = setInterval(() => {
      setFrame((f) => (f + stride * 2 >= maxFrame ? 0 : f + stride * 2));
    }, stepMs);
    return () => clearInterval(timerRef.current);
  }, [playing, vid, speed, stride, maxFrame]);

  useEffect(() => {
    if (!vid || vid.camera === 'mosaic') {
      setDets(null);
      return;
    }
    fetch(`/api/frame_detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(vid.camera)}&frame=${frame}`)
      .then((r) => r.json())
      .then(setDets)
      .catch(() => setDets(null));
  }, [run, vid, frame]);

  if (!videos) return <GridCardsSkeleton cols={2} cards={2} height={360} />;
  if (!vid) return <div className="card">No video assets found for run {run}.</div>;

  const isMosaic = vid.camera === 'mosaic';
  const frameImgUrl = isMosaic
    ? null
    : `/api/frame?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(vid.camera)}&frame=${frame}&annotate=${annotate ? '1' : '0'}&gid=${encodeURIComponent(gidFilter)}&width=1080`;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card" style={{ padding: '14px 18px', display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <Film size={15} />
          <select
            className="select"
            value={vid.id}
            onChange={(e) => { setSelectedId(e.target.value); setFrame(0); setPlaying(false); }}
          >
            {videos.map((v) => (
              <option key={v.id} value={v.id}>
                {v.label} ({v.size_mb} MB)
              </option>
            ))}
          </select>
          <span className="badge mono">{vid.kind.replace(/_/g, ' ')}</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <a className="btn" href={`/api/video_file?path=${encodeURIComponent(vid.rel_path)}`} download>
            <Download size={14} /> Download MP4
          </a>
        </div>
      </div>

      {isMosaic ? (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">{vid.label}</h3>
            <span className="card-sub">OpenCV FMP4/MP4 mosaic file ({vid.size_mb} MB) — download or inspect individual camera overlays above</span>
          </div>
          <video controls style={{ width: '100%', maxHeight: 520, background: '#000' }} src={`/api/video_file?path=${encodeURIComponent(vid.rel_path)}`} />
        </div>
      ) : (
        <div className="split-layout" style={{ gridTemplateColumns: 'minmax(480px, 1.8fr) minmax(280px, 0.9fr)' }}>
          <div className="card" style={{ padding: 14 }}>
            <div className="video-stage">
              <img src={frameImgUrl} alt={vid.label} />
            </div>

            <div style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <input
                  type="range"
                  className="range-slider"
                  min={0}
                  max={maxFrame}
                  step={stride}
                  value={frame}
                  onChange={(e) => setFrame(Number(e.target.value))}
                  style={{ flex: 1 }}
                />
                <span className="mono nowrap" style={{ fontSize: 12, minWidth: 140, textAlign: 'right' }}>
                  f {frame} / {maxFrame} ({fmtTime(frame / Math.max(vid.fps || 25, 1))})
                </span>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <button className="btn btn-sm" onClick={() => setFrame((f) => Math.max(0, f - stride * 20))} title="Back 20 steps">
                    <SkipBack size={13} /> -20
                  </button>
                  <button className="btn btn-sm btn-primary" onClick={() => setPlaying((p) => !p)}>
                    {playing ? <Pause size={13} /> : <Play size={13} />}
                    {playing ? 'Pause' : 'Play'}
                  </button>
                  <button className="btn btn-sm" onClick={() => setFrame((f) => Math.min(maxFrame, f + stride * 20))} title="Forward 20 steps">
                    +20 <SkipForward size={13} />
                  </button>
                  <button className="btn btn-sm" onClick={() => { setPlaying(false); setFrame(0); }} title="Reset to frame 0">
                    <RotateCcw size={13} />
                  </button>
                  <span className="card-sub mono" style={{ marginLeft: 4 }}>Space · ←/→</span>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <div className="seg-control">
                    {[0.5, 1, 2, 4].map((sp) => (
                      <button key={sp} type="button" className={`seg-btn ${speed === sp ? 'active' : ''}`} onClick={() => setSpeed(sp)}>
                        {sp}x
                      </button>
                    ))}
                  </div>
                  <button className={`btn btn-sm ${annotate ? 'btn-primary' : ''}`} onClick={() => setAnnotate((a) => !a)}>
                    Overlay {annotate ? 'On' : 'Off'}
                  </button>
                  <input
                    className="input mono"
                    style={{ width: 92, height: 30, fontSize: 12 }}
                    placeholder="GID filter"
                    value={gidFilter}
                    onChange={(e) => setGidFilter(e.target.value.replace(/[^0-9]/g, ''))}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Frame Detections</h3>
              <span className="badge mono">{(dets?.detections || []).length}</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 540, overflowY: 'auto' }}>
              {(dets?.detections || []).length === 0 ? (
                <div className="card-sub">No tracked detections on frame {frame}.</div>
              ) : (
                dets.detections.map((d) => (
                  <div
                    key={`${d.tracklet_id}-${d.local_id}`}
                    className="card-interactive"
                    style={{
                      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
                      padding: 8, border: '1px solid var(--border)', borderRadius: 'var(--radius-sm)',
                      cursor: 'pointer',
                    }}
                    onClick={() => onSelectGid(d.global_id)}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <div style={{ width: 38, height: 60, flexShrink: 0 }}>
                        <ImageWithSkeleton
                          src={`/api/crop?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(vid.camera)}&frame=${dets.matched_frame}&x1=${d.box[0]}&y1=${d.box[1]}&x2=${d.box[2]}&y2=${d.box[3]}`}
                          alt={`G${d.global_id}`}
                          style={{ width: 38, height: 60, objectFit: 'cover', borderRadius: 4, display: 'block' }}
                        />
                      </div>
                      <div>
                        <div style={{ fontWeight: 600 }} className="mono">
                          G{d.global_id} <span style={{ color: 'var(--ink-muted)', fontWeight: 400 }}>· L{d.local_id}</span>
                        </div>
                        <div style={{ fontSize: 11, color: 'var(--ink-muted)' }} className="mono">
                          conf {d.conf.toFixed(2)} · pur {(d.purity * 100).toFixed(0)}%
                        </div>
                      </div>
                    </div>
                    <span className={`badge ${tierBadgeClass(d.confidence)}`}>{d.confidence || '-'}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export function GalleryView({ run, cameras, onSelectGid }) {
  const [mode, setMode] = useState('crops');
  const [cameraFilter, setCameraFilter] = useState('');
  const [gidFilter, setGidFilter] = useState('');
  const [minConf, setMinConf] = useState(0);
  const [data, setData] = useState(null);
  const [offset, setOffset] = useState(0);
  const [sheets, setSheets] = useState(null);
  const [modalItem, setModalItem] = useState(null);

  useEffect(() => {
    setData(null);
    fetch(`/api/detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(cameraFilter)}&gid=${encodeURIComponent(gidFilter)}&min_conf=${minConf}&limit=36&offset=${offset}`)
      .then((r) => r.json())
      .then(setData);
  }, [run, cameraFilter, gidFilter, minConf, offset]);

  useEffect(() => {
    setSheets(null);
    fetch(`/api/identities?run=${encodeURIComponent(run)}&multi_only=1&limit=100`)
      .then((r) => r.json())
      .then((d) => setSheets((d.items || []).filter((x) => x.gallery_file)));
  }, [run]);

  useEffect(() => {
    if (!modalItem) return undefined;
    const onKey = (e) => { if (e.key === 'Escape') setModalItem(null); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [modalItem]);

  const hasGalleryFilters = Boolean(cameraFilter || gidFilter || minConf > 0);
  const resetGalleryFilters = () => {
    setCameraFilter('');
    setGidFilter('');
    setMinConf(0);
    setOffset(0);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div className="card" style={{ padding: '12px 18px', display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
        <div className="seg-control">
          <button type="button" className={`seg-btn ${mode === 'crops' ? 'active' : ''}`} onClick={() => setMode('crops')}>
            <LayoutGrid size={13} /> Detection Snapshots ({data?.total ?? '…'})
          </button>
          <button type="button" className={`seg-btn ${mode === 'sheets' ? 'active' : ''}`} onClick={() => setMode('sheets')}>
            <Camera size={13} /> Identity Contact Sheets ({sheets?.length ?? '…'})
          </button>
        </div>

        {mode === 'crops' && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
            <select className="select" value={cameraFilter} onChange={(e) => { setCameraFilter(e.target.value); setOffset(0); }}>
              <option value="">All cameras</option>
              {cameras.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
            <div className="search-field">
              <Search size={14} />
              <input
                className="input mono"
                style={{ width: 128 }}
                placeholder="Global ID"
                value={gidFilter}
                onChange={(e) => { setGidFilter(e.target.value.replace(/[^0-9]/g, '')); setOffset(0); }}
              />
            </div>
            <label className="card-sub" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              Min Conf: <span className="mono">{minConf.toFixed(2)}</span>
              <input type="range" className="range-slider" min={0} max={0.9} step={0.05} value={minConf} onChange={(e) => { setMinConf(Number(e.target.value)); setOffset(0); }} />
            </label>
            {hasGalleryFilters && (
              <button className="btn btn-sm" onClick={resetGalleryFilters}>
                <RotateCcw size={12} /> Reset
              </button>
            )}
          </div>
        )}
      </div>

      {mode === 'crops' ? (
        !data ? (
          <GridCardsSkeleton cols={4} cards={12} height={190} />
        ) : data.items.length === 0 ? (
          <div className="card">
            <div className="empty-state">
              <div className="empty-state-icon"><Search size={18} /></div>
              <div style={{ fontWeight: 600, color: 'var(--ink)' }}>No matching detection snapshots</div>
              <div className="card-sub">Try clearing the Global ID or confidence threshold filter.</div>
              {hasGalleryFilters && (
                <button className="btn btn-sm" style={{ marginTop: 6 }} onClick={resetGalleryFilters}>
                  <RotateCcw size={12} /> Reset Filters
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(175px, 1fr))', gap: 12 }}>
              {data.items.map((it) => (
                <div key={it.tracklet_id} className="card card-interactive" style={{ padding: 10, cursor: 'pointer' }} onClick={() => setModalItem(it)}>
                  <div style={{ borderRadius: 6, overflow: 'hidden', height: 190, marginBottom: 8 }}>
                    <ImageWithSkeleton
                      src={`/api/crop?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(it.camera)}&frame=${it.frame}&x1=${it.box[0]}&y1=${it.box[1]}&x2=${it.box[2]}&y2=${it.box[3]}`}
                      alt={`G${it.global_id}`}
                      style={{ width: '100%', height: 190, objectFit: 'cover', display: 'block' }}
                    />
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span className="badge badge-solid mono">G{it.global_id}</span>
                    <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>L{it.local_id} · #{it.tracklet_id}</span>
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--ink-secondary)', marginTop: 5 }} className="mono">
                    {it.camera.replace('_camera_', ' C')} · {fmtTime(it.time_sec)}
                  </div>
                  <div style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 2, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }} className="mono">
                    <span>c {it.mean_conf.toFixed(2)} · q {it.mean_quality.toFixed(2)}</span>
                    <span className={`badge ${tierBadgeClass(it.confidence)}`} style={{ padding: '1px 6px', fontSize: 10 }}>{it.confidence}</span>
                  </div>
                </div>
              ))}
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="card-sub">Showing {data.items.length} of {data.total} sampled tracklet detections</span>
              <div style={{ display: 'flex', gap: 8 }}>
                <button className="btn" disabled={offset === 0} onClick={() => setOffset((o) => Math.max(0, o - 36))}>Previous</button>
                <button className="btn" disabled={offset + 36 >= data.total} onClick={() => setOffset((o) => o + 36)}>Next</button>
              </div>
            </div>
          </>
        )
      ) : !sheets ? (
        <GridCardsSkeleton cols={2} cards={4} height={180} />
      ) : sheets.length === 0 ? (
        <div className="card">
          <div className="empty-state">
            <div className="empty-state-icon"><Camera size={18} /></div>
            <div style={{ fontWeight: 600, color: 'var(--ink)' }}>No identity contact sheets found</div>
            <div className="card-sub">Switch to Detection Snapshots or choose a run with rendered gallery images.</div>
          </div>
        </div>
      ) : (
        <div className="grid-2">
          {sheets.map((it) => (
            <div key={it.global_id} className="card card-interactive" style={{ padding: 12, cursor: 'pointer' }} onClick={() => onSelectGid(it.global_id)}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <span className="badge badge-solid mono">G{it.global_id}</span>
                <span className="card-sub mono">{it.camera_count} cams · {it.tracklet_count} tracklets · {it.confidence}</span>
              </div>
              <ImageWithSkeleton
                src={`/api/asset?run=${encodeURIComponent(run)}&file=${encodeURIComponent(it.gallery_file)}`}
                alt={`G${it.global_id}`}
                style={{ width: '100%', height: 155, objectFit: 'contain', borderRadius: 6, border: '1px solid var(--border)', display: 'block', background: '#fff' }}
              />
            </div>
          ))}
        </div>
      )}

      {modalItem && (
        <div className="modal-backdrop" onClick={() => setModalItem(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title mono">
                Global ID G{modalItem.global_id} · {modalItem.camera} · Frame {modalItem.frame} ({fmtTime(modalItem.time_sec)})
              </h3>
              <div style={{ display: 'flex', gap: 8 }}>
                <button className="btn btn-primary" onClick={() => { onSelectGid(modalItem.global_id); setModalItem(null); }}>
                  Open Identity Profile
                </button>
                <button className="btn" onClick={() => setModalItem(null)}><X size={14} /></button>
              </div>
            </div>
            <div className="video-stage">
              <ImageWithSkeleton
                src={`/api/frame?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(modalItem.camera)}&frame=${modalItem.frame}&annotate=1&gid=${modalItem.global_id}&width=1080`}
                alt="Frame Preview"
                style={{ width: '100%', height: 'auto', display: 'block' }}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
