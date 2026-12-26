import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera, ChevronLeft, ChevronRight, Download, Eye, Film, LayoutGrid,
  Maximize2, Minimize2, Pause, Play, RotateCcw, Search, SkipBack,
  SkipForward, SlidersHorizontal, X,
} from 'lucide-react';
import { LuVideo } from 'react-icons/lu';
import { Pagination } from './Pagination.jsx';
import { GridCardsSkeleton, ImageWithSkeleton, TableSkeleton } from './Skeletons.jsx';

function fmtTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

export function gidColorStyle(gid) {
  const idx = Math.abs(Math.trunc(Number(gid) || 0));
  const h = (((idx * 0.6180339887498949) % 1) + 1) % 1;
  const s = 0.78 + (idx % 3) * 0.07;
  const v = 0.94 - (Math.floor(idx / 3) % 2) * 0.10;
  const i = Math.floor(h * 6);
  const f = h * 6 - i;
  const p = v * (1 - s);
  const q = v * (1 - f * s);
  const t = v * (1 - (1 - f) * s);
  const [r, g, b] = [
    [v, t, p],
    [q, v, p],
    [p, v, t],
    [p, q, v],
    [t, p, v],
    [v, p, q],
  ][i % 6];
  const ri = Math.round(r * 255);
  const gi = Math.round(g * 255);
  const bi = Math.round(b * 255);
  const lum = 0.299 * ri + 0.587 * gi + 0.114 * bi;
  const bg = `rgb(${ri}, ${gi}, ${bi})`;
  return { background: bg, color: lum > 158 ? '#09090b' : '#ffffff', borderColor: bg, fontWeight: 600 };
}

function tierBadgeClass(tier) {
  if (tier === 'confirmed') return 'badge-good';
  if (tier === 'probable') return 'badge-info';
  if (tier === 'uncertain') return 'badge-warn';
  if (tier === 'rejected') return 'badge-danger';
  return '';
}

const LIVE_SPEEDS = [
  { key: 0.5, label: '0.5x', step: 1, fps: 5 },
  { key: 1, label: '1x', step: 2, fps: 8 },
  { key: 2, label: '2x', step: 4, fps: 10 },
  { key: 4, label: '4x', step: 8, fps: 12 },
];

export function LiveMonitoringView({ run, camerasData, loading, onSelectGid }) {
  const cameras = useMemo(() => camerasData?.cameras || [], [camerasData]);
  const [selectedCam, setSelectedCam] = useState(null);
  const [fullscreenCam, setFullscreenCam] = useState(null);
  const [gridCols, setGridCols] = useState(2);
  const [playingMap, setPlayingMap] = useState({});
  const [boxMap, setBoxMap] = useState({});
  const [speedMap, setSpeedMap] = useState({});
  const [gidFilter, setGidFilter] = useState('');
  const [frameMap, setFrameMap] = useState({});
  const [frameDets, setFrameDets] = useState(null);
  const [fsDets, setFsDets] = useState(null);
  const [detPage, setDetPage] = useState(0);
  const [detPageSize, setDetPageSize] = useState(10);

  useEffect(() => {
    if (cameras.length > 0) {
      const initFrames = {};
      const initPlay = {};
      const initBoxes = {};
      const initSpeed = {};
      cameras.forEach((c) => {
        initFrames[c.camera] = c.sample_frame || 0;
        initPlay[c.camera] = false;
        initBoxes[c.camera] = true;
        initSpeed[c.camera] = 1;
      });
      setFrameMap(initFrames);
      setPlayingMap(initPlay);
      setBoxMap(initBoxes);
      setSpeedMap(initSpeed);
      setFullscreenCam(null);
      if (!selectedCam || !cameras.some((c) => c.camera === selectedCam)) {
        setSelectedCam(cameras[0].camera);
      }
    }
  }, [run, cameras]);

  const activeCamObj = useMemo(
    () => cameras.find((c) => c.camera === selectedCam) || cameras[0],
    [cameras, selectedCam]
  );

  const fsCamObj = useMemo(
    () => cameras.find((c) => c.camera === fullscreenCam) || null,
    [cameras, fullscreenCam]
  );

  const curFrame = activeCamObj ? (frameMap[activeCamObj.camera] ?? activeCamObj.sample_frame ?? 0) : 0;
  const fsFrame = fsCamObj ? (frameMap[fsCamObj.camera] ?? fsCamObj.sample_frame ?? 0) : 0;

  useEffect(() => {
    if (!activeCamObj) return;
    setDetPage(0);
    fetch(`/api/frame_detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(activeCamObj.camera)}&frame=${curFrame}`)
      .then((r) => r.json())
      .then(setFrameDets)
      .catch(() => setFrameDets(null));
  }, [run, activeCamObj, curFrame]);

  useEffect(() => {
    if (!fsCamObj) {
      setFsDets(null);
      return;
    }
    fetch(`/api/frame_detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(fsCamObj.camera)}&frame=${fsFrame}`)
      .then((r) => r.json())
      .then(setFsDets)
      .catch(() => setFsDets(null));
  }, [run, fsCamObj, fsFrame]);

  const stepCam = (camObj, delta) => {
    if (!camObj) return;
    const cam = camObj.camera;
    const maxF = Math.max((camObj.n_frames || 1) - 1, 1);
    setPlayingMap((p) => ({ ...p, [cam]: false }));
    setFrameMap((m) => ({
      ...m,
      [cam]: Math.max(0, Math.min(maxF, (m[cam] ?? camObj.sample_frame ?? 0) + delta)),
    }));
  };

  const resetCam = (camObj) => {
    if (!camObj) return;
    const cam = camObj.camera;
    setPlayingMap((p) => ({ ...p, [cam]: false }));
    setFrameMap((m) => ({ ...m, [cam]: camObj.sample_frame || 0 }));
  };

  const togglePlayCam = (cam) => {
    setPlayingMap((p) => ({ ...p, [cam]: !p[cam] }));
  };

  const toggleBoxesCam = (cam) => {
    setBoxMap((b) => ({ ...b, [cam]: b[cam] === false }));
  };

  const setSpeedCam = (cam, sp) => {
    setSpeedMap((s) => ({ ...s, [cam]: sp }));
  };

  const allPlaying = cameras.length > 0 && cameras.every((c) => Boolean(playingMap[c.camera]));
  const allBoxesOn = cameras.length > 0 && cameras.every((c) => boxMap[c.camera] !== false);

  const toggleAllStreams = () => {
    const target = !allPlaying;
    const next = {};
    cameras.forEach((c) => { next[c.camera] = target; });
    setPlayingMap(next);
  };

  const toggleAllBoxes = () => {
    const target = !allBoxesOn;
    const next = {};
    cameras.forEach((c) => { next[c.camera] = target; });
    setBoxMap(next);
  };

  const resetAllCameras = () => {
    const nextF = {};
    const nextP = {};
    cameras.forEach((c) => {
      nextF[c.camera] = c.sample_frame || 0;
      nextP[c.camera] = false;
    });
    setFrameMap(nextF);
    setPlayingMap(nextP);
  };

  useEffect(() => {
    if (!fsCamObj) return undefined;
    const onKey = (e) => {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
      if (e.key === 'Escape') {
        e.preventDefault();
        setFullscreenCam(null);
      } else if (e.key === ' ') {
        e.preventDefault();
        togglePlayCam(fsCamObj.camera);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        stepCam(fsCamObj, e.shiftKey ? -25 : -1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        stepCam(fsCamObj, e.shiftKey ? 25 : 1);
      } else if (e.key.toLowerCase() === 'b') {
        e.preventDefault();
        toggleBoxesCam(fsCamObj.camera);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [fsCamObj]);

  const buildCamUrl = (c, width = 960) => {
    const cam = c.camera;
    const fr = frameMap[cam] ?? c.sample_frame ?? 0;
    const showBox = boxMap[cam] !== false;
    const isPlaying = Boolean(playingMap[cam]);
    const spCfg = LIVE_SPEEDS.find((s) => s.key === (speedMap[cam] ?? 1)) || LIVE_SPEEDS[1];
    const qs = `run=${encodeURIComponent(run)}&camera=${encodeURIComponent(cam)}&annotate=${showBox ? '1' : '0'}&gid=${encodeURIComponent(gidFilter)}`;
    return isPlaying
      ? `/api/stream?${qs}&start=${fr}&step=${spCfg.step}&fps=${spCfg.fps}&width=${width}`
      : `/api/frame?${qs}&frame=${fr}&width=${width}`;
  };

  const downloadSnapshot = (c) => {
    const cam = c.camera;
    const fr = frameMap[cam] ?? c.sample_frame ?? 0;
    const showBox = boxMap[cam] !== false;
    const url = `/api/frame?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(cam)}&frame=${fr}&annotate=${showBox ? '1' : '0'}&gid=${encodeURIComponent(gidFilter)}&width=1920`;
    const a = document.createElement('a');
    a.href = url;
    a.download = `${run}_${cam}_f${fr}.jpg`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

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
      <div className="card" style={{ padding: '12px 16px', display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <button className={`btn ${allPlaying ? 'btn-primary' : ''}`} onClick={toggleAllStreams}>
            {allPlaying ? <Pause size={14} /> : <LuVideo size={15} />}
            {allPlaying ? 'Pause All Streams' : 'Play All Streams'}
          </button>
          <button className={`btn ${allBoxesOn ? 'btn-primary' : ''}`} onClick={toggleAllBoxes}>
            <SlidersHorizontal size={14} />
            All Boxes {allBoxesOn ? 'On' : 'Off'}
          </button>
          <button className="btn" onClick={resetAllCameras} title="Reset all cameras to initial active frame">
            <RotateCcw size={14} /> Reset All
          </button>
          <div className="seg-control">
            <button type="button" className={`seg-btn ${gridCols === 2 ? 'active' : ''}`} onClick={() => setGridCols(2)}>2×2 Grid</button>
            <button type="button" className={`seg-btn ${gridCols === 1 ? 'active' : ''}`} onClick={() => setGridCols(1)}>Wide 1-Col</button>
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="card-sub">Filter Global ID:</span>
          <input
            className="input mono"
            style={{ width: 108 }}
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

      <div className={gridCols === 2 ? 'grid-2' : ''} style={gridCols === 1 ? { display: 'flex', flexDirection: 'column', gap: 16 } : undefined}>
        {cameras.map((c) => {
          const cam = c.camera;
          const fr = frameMap[cam] ?? c.sample_frame ?? 0;
          const isPlaying = Boolean(playingMap[cam]);
          const showBox = boxMap[cam] !== false;
          const speedVal = speedMap[cam] ?? 1;
          const srcUrl = buildCamUrl(c, gridCols === 1 ? 1280 : 960);
          const isSel = activeCamObj?.camera === cam;
          const maxF = Math.max((c.n_frames || 1) - 1, 1);

          return (
            <div
              key={cam}
              className="card card-interactive"
              style={{
                padding: 14,
                borderColor: isSel ? 'var(--accent)' : 'var(--border)',
                boxShadow: isSel ? '0 0 0 1.5px var(--accent), 0 8px 20px var(--accent-soft)' : undefined,
                cursor: 'pointer',
              }}
              onClick={() => setSelectedCam(cam)}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, gap: 8, flexWrap: 'wrap' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  {isPlaying ? <span className="run-dot" /> : <LuVideo size={15} />}
                  <strong style={{ fontSize: 13 }}>{cam}</strong>
                  {isPlaying && <span className="badge badge-good">LIVE {speedVal}x</span>}
                  {!isPlaying && isSel && <span className="badge badge-info">Inspecting</span>}
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }} onClick={(e) => e.stopPropagation()}>
                  <span className="badge mono">{c.fps} fps</span>
                  <span className="badge mono">{c.unique_global_ids} GIDs</span>
                  <button
                    type="button"
                    className={`btn btn-sm ${showBox ? 'btn-primary' : ''}`}
                    style={{ padding: '0 8px' }}
                    onClick={() => toggleBoxesCam(cam)}
                    title={showBox ? 'Hide bounding boxes on this camera' : 'Show bounding boxes on this camera'}
                  >
                    <SlidersHorizontal size={12} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ padding: '0 8px' }}
                    onClick={() => downloadSnapshot(c)}
                    title="Download HD annotated frame"
                  >
                    <Download size={12} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ padding: '0 8px' }}
                    onClick={() => {
                      setSelectedCam(cam);
                      setFullscreenCam(cam);
                    }}
                    title="Fullscreen view (F / Double-click)"
                  >
                    <Maximize2 size={12} />
                  </button>
                </div>
              </div>

              <div
                className="video-stage"
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  setSelectedCam(cam);
                  setFullscreenCam(cam);
                }}
                title="Double-click for fullscreen"
              >
                {c.has_source_video ? (
                  isPlaying ? (
                    <img src={srcUrl} alt={cam} style={{ maxHeight: gridCols === 1 ? 460 : 280 }} />
                  ) : (
                    <ImageWithSkeleton src={srcUrl} alt={cam} style={{ width: '100%', height: gridCols === 1 ? 440 : 260, objectFit: 'contain', display: 'block' }} />
                  )
                ) : (
                  <div style={{ padding: 48, textAlign: 'center', color: 'var(--ink-muted)' }}>Source video unavailable on disk</div>
                )}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 10, gap: 10 }} onClick={(e) => e.stopPropagation()}>
                <input
                  type="range"
                  className="range-slider"
                  min={0}
                  max={maxF}
                  value={fr}
                  onChange={(e) => {
                    setPlayingMap((p) => ({ ...p, [cam]: false }));
                    setFrameMap((m) => ({ ...m, [cam]: Number(e.target.value) }));
                  }}
                  style={{ flex: 1 }}
                />
                <span className="mono nowrap" style={{ fontSize: 11, color: 'var(--ink-secondary)', minWidth: 100, textAlign: 'right' }}>
                  f {fr} ({fmtTime(fr / Math.max(c.fps, 1))})
                </span>
              </div>

              <div className="live-cam-controls" onClick={(e) => e.stopPropagation()}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${isPlaying ? 'btn-primary' : ''}`}
                    onClick={() => togglePlayCam(cam)}
                    title={isPlaying ? 'Pause stream' : 'Play stream'}
                  >
                    {isPlaying ? <Pause size={12} /> : <Play size={12} />}
                    <span>{isPlaying ? 'Pause' : 'Play'}</span>
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => stepCam(c, -25)} title="Back 25 frames (~1s)">
                    <SkipBack size={12} /> -25f
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => stepCam(c, -1)} title="Previous frame">
                    <ChevronLeft size={12} />
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => stepCam(c, 1)} title="Next frame">
                    <ChevronRight size={12} />
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => stepCam(c, 25)} title="Forward 25 frames (~1s)">
                    +25f <SkipForward size={12} />
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => resetCam(c)} title="Jump to first active frame">
                    <RotateCcw size={12} />
                  </button>
                </div>

                <div className="seg-control">
                  {LIVE_SPEEDS.map((sp) => (
                    <button
                      key={sp.key}
                      type="button"
                      className={`seg-btn ${speedVal === sp.key ? 'active' : ''}`}
                      onClick={() => setSpeedCam(cam, sp.key)}
                      style={{ padding: '2px 7px', fontSize: 10.5 }}
                    >
                      {sp.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {fsCamObj && (
        <div className="live-fs-overlay">
          <div className="live-fs-top">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              {playingMap[fsCamObj.camera] ? <span className="run-dot" /> : <LuVideo size={16} />}
              <strong className="mono" style={{ fontSize: 14 }}>{fsCamObj.camera}</strong>
              <span className="badge mono" style={{ background: '#18181b', borderColor: '#3f3f46', color: '#a1a1aa' }}>
                {fsCamObj.fps} fps · {fsCamObj.unique_global_ids} GIDs
              </span>
              <div className="seg-control">
                {cameras.map((c) => (
                  <button
                    key={c.camera}
                    type="button"
                    className={`seg-btn ${c.camera === fsCamObj.camera ? 'active' : ''}`}
                    onClick={() => {
                      setSelectedCam(c.camera);
                      setFullscreenCam(c.camera);
                    }}
                    style={{ fontSize: 11 }}
                  >
                    {c.camera.replace('bullpen_camera_', 'Bullpen C').replace('entrance_camera_', 'Entrance C')}
                  </button>
                ))}
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <input
                className="input mono"
                style={{ width: 106, height: 30, fontSize: 12 }}
                placeholder="Filter GID..."
                value={gidFilter}
                onChange={(e) => setGidFilter(e.target.value.replace(/[^0-9]/g, ''))}
              />
              <button
                type="button"
                className={`btn btn-sm ${boxMap[fsCamObj.camera] !== false ? 'btn-primary' : ''}`}
                onClick={() => toggleBoxesCam(fsCamObj.camera)}
                title="Toggle Boxes (B)"
              >
                <SlidersHorizontal size={12} /> Boxes {boxMap[fsCamObj.camera] !== false ? 'On' : 'Off'}
              </button>
              <button type="button" className="btn btn-sm" onClick={() => downloadSnapshot(fsCamObj)} title="Save HD Frame">
                <Download size={12} /> Snapshot
              </button>
              <button type="button" className="btn btn-sm" onClick={() => setFullscreenCam(null)} title="Exit Fullscreen (Esc)">
                <Minimize2 size={12} /> Exit Fullscreen
              </button>
            </div>
          </div>

          <div className="live-fs-stage">
            {fsCamObj.has_source_video ? (
              <img src={buildCamUrl(fsCamObj, 1440)} alt={fsCamObj.camera} />
            ) : (
              <div style={{ color: '#a1a1aa' }}>Source video unavailable on disk</div>
            )}
          </div>

          <div className="live-fs-dock">
            {(fsDets?.detections || []).length > 0 && !playingMap[fsCamObj.camera] && (
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <span className="mono" style={{ fontSize: 11, color: '#a1a1aa', marginRight: 4 }}>
                  Detected ({fsDets.detections.length}):
                </span>
                {fsDets.detections.slice(0, 14).map((d) => (
                  <button
                    key={`${d.tracklet_id}-${d.local_id}`}
                    type="button"
                    className="badge mono"
                    style={{ ...gidColorStyle(d.global_id), cursor: 'pointer' }}
                    onClick={() => {
                      setFullscreenCam(null);
                      onSelectGid(d.global_id);
                    }}
                    title={`Inspect G${d.global_id} (conf ${d.conf.toFixed(2)})`}
                  >
                    G{d.global_id} · {Math.round(d.conf * 100)}%
                  </button>
                ))}
              </div>
            )}

            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <input
                type="range"
                className="range-slider"
                min={0}
                max={Math.max((fsCamObj.n_frames || 1) - 1, 1)}
                value={fsFrame}
                onChange={(e) => {
                  setPlayingMap((p) => ({ ...p, [fsCamObj.camera]: false }));
                  setFrameMap((m) => ({ ...m, [fsCamObj.camera]: Number(e.target.value) }));
                }}
                style={{ flex: 1 }}
              />
              <span className="mono nowrap" style={{ fontSize: 12, color: '#e4e4e7', minWidth: 120, textAlign: 'right' }}>
                f {fsFrame} / {fsCamObj.n_frames} ({fmtTime(fsFrame / Math.max(fsCamObj.fps, 1))})
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`btn btn-sm ${playingMap[fsCamObj.camera] ? 'btn-primary' : ''}`}
                  onClick={() => togglePlayCam(fsCamObj.camera)}
                  title="Play / Pause (Space)"
                >
                  {playingMap[fsCamObj.camera] ? <Pause size={13} /> : <Play size={13} />}
                  <span>{playingMap[fsCamObj.camera] ? 'Pause Stream' : 'Play Stream'}</span>
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepCam(fsCamObj, -25)} title="Shift+Left">
                  <SkipBack size={12} /> -25f
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepCam(fsCamObj, -1)} title="Left arrow">
                  <ChevronLeft size={12} /> -1f
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepCam(fsCamObj, 1)} title="Right arrow">
                  +1f <ChevronRight size={12} />
                </button>
                <button type="button" className="btn btn-sm" onClick={() => stepCam(fsCamObj, 25)} title="Shift+Right">
                  +25f <SkipForward size={12} />
                </button>
                <button type="button" className="btn btn-sm" onClick={() => resetCam(fsCamObj)}>
                  <RotateCcw size={12} /> Reset
                </button>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span className="mono" style={{ fontSize: 10.5, color: '#71717a' }}>
                  Space Play · ←/→ Step · B Boxes · Esc Exit
                </span>
                <div className="seg-control">
                  {LIVE_SPEEDS.map((sp) => (
                    <button
                      key={sp.key}
                      type="button"
                      className={`seg-btn ${(speedMap[fsCamObj.camera] ?? 1) === sp.key ? 'active' : ''}`}
                      onClick={() => setSpeedCam(fsCamObj.camera, sp.key)}
                    >
                      {sp.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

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
                  (frameDets.detections || [])
                    .slice(detPage * detPageSize, (detPage + 1) * detPageSize)
                    .map((d) => (
                    <tr key={`${d.tracklet_id}-${d.local_id}`} className="clickable" onClick={() => onSelectGid(d.global_id)}>
                      <td><span className="badge mono" style={gidColorStyle(d.global_id)}>G{d.global_id}</span></td>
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
          {(frameDets?.detections || []).length > detPageSize && (
            <Pagination
              total={(frameDets?.detections || []).length}
              page={detPage}
              pageSize={detPageSize}
              pageSizes={[10, 20, 40]}
              onPageChange={setDetPage}
              onPageSizeChange={setDetPageSize}
              unit="detections"
            />
          )}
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
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span className="badge mono" style={gidColorStyle(d.global_id)}>G{d.global_id}</span>
                          <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-muted)' }}>L{d.local_id}</span>
                        </div>
                        <div style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 2 }} className="mono">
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
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(18);
  const [sheets, setSheets] = useState(null);
  const [sheetPage, setSheetPage] = useState(0);
  const [sheetPageSize, setSheetPageSize] = useState(6);
  const [modalItem, setModalItem] = useState(null);

  useEffect(() => {
    setPage(0);
  }, [run, cameraFilter, gidFilter, minConf]);

  useEffect(() => {
    setData(null);
    fetch(`/api/detections?run=${encodeURIComponent(run)}&camera=${encodeURIComponent(cameraFilter)}&gid=${encodeURIComponent(gidFilter)}&min_conf=${minConf}&limit=${pageSize}&offset=${page * pageSize}`)
      .then((r) => r.json())
      .then(setData);
  }, [run, cameraFilter, gidFilter, minConf, page, pageSize]);

  useEffect(() => {
    setSheets(null);
    setSheetPage(0);
    fetch(`/api/identities?run=${encodeURIComponent(run)}&multi_only=1&limit=500`)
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
    setPage(0);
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
            <select className="select" value={cameraFilter} onChange={(e) => { setCameraFilter(e.target.value); setPage(0); }}>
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
                onChange={(e) => { setGidFilter(e.target.value.replace(/[^0-9]/g, '')); setPage(0); }}
              />
            </div>
            <label className="card-sub" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              Min Conf: <span className="mono">{minConf.toFixed(2)}</span>
              <input type="range" className="range-slider" min={0} max={0.9} step={0.05} value={minConf} onChange={(e) => { setMinConf(Number(e.target.value)); setPage(0); }} />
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
                    <span className="badge mono" style={gidColorStyle(it.global_id)}>G{it.global_id}</span>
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
            <div className="card" style={{ padding: '10px 16px' }}>
              <Pagination
                total={data.total || 0}
                page={page}
                pageSize={pageSize}
                pageSizes={[12, 18, 36, 72]}
                onPageChange={setPage}
                onPageSizeChange={setPageSize}
                unit="snapshots"
              />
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
        <>
        <div className="grid-2">
          {sheets.slice(sheetPage * sheetPageSize, (sheetPage + 1) * sheetPageSize).map((it) => (
            <div key={it.global_id} className="card card-interactive" style={{ padding: 12, cursor: 'pointer' }} onClick={() => onSelectGid(it.global_id)}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                <span className="badge mono" style={gidColorStyle(it.global_id)}>G{it.global_id}</span>
                <span className="card-sub mono">{it.camera_count} cams · {it.tracklet_count} tracklets · {it.confidence}</span>
              </div>
              <ImageWithSkeleton
                src={`/api/asset?run=${encodeURIComponent(run)}&file=${encodeURIComponent(it.gallery_file)}`}
                alt={`G${it.global_id}`}
                style={{ width: '100%', height: 155, objectFit: 'contain', borderRadius: 6, border: '1px solid var(--border)', display: 'block', background: 'var(--surface)' }}
              />
            </div>
          ))}
        </div>
        <div className="card" style={{ padding: '10px 16px' }}>
          <Pagination
            total={sheets.length}
            page={sheetPage}
            pageSize={sheetPageSize}
            pageSizes={[6, 12, 24]}
            onPageChange={setSheetPage}
            onPageSizeChange={setSheetPageSize}
            unit="contact sheets"
          />
        </div>
        </>
      )}

      {modalItem && (
        <div className="modal-backdrop" onClick={() => setModalItem(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <span className="badge mono" style={gidColorStyle(modalItem.global_id)}>G{modalItem.global_id}</span>
                <span>{modalItem.camera} · Frame {modalItem.frame} ({fmtTime(modalItem.time_sec)})</span>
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
