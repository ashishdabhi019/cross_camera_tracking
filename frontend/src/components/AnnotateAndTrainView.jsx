import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCheck, CheckCircle2, Copy, Download, Eraser, Eye, EyeOff, FolderInput,
  Hand, ImagePlus, Keyboard, Maximize2, Minimize2, MousePointer,
  Play, Plus, Redo2, RefreshCw,
  Save, SkipForward, Sparkles, Square, Trash2, Undo2, Upload, ZoomIn, ZoomOut,
} from 'lucide-react';
import { Pagination } from './Pagination.jsx';
import { useToast } from './Toast.jsx';
import { gidColorStyle } from './VideoAndLiveViews.jsx';

const HANDLES = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];

function personColorStyle(personId) {
  const s = String(personId || '').trim();
  if (!s || s === 'person') {
    return { background: '#16a34a', color: '#ffffff', borderColor: '#16a34a' };
  }
  const numMatch = s.match(/(\d+)$/);
  if (numMatch) {
    return gidColorStyle(Number(numMatch[1]));
  }
  let hash = 0;
  for (let i = 0; i < s.length; i++) {
    hash = (hash * 31 + s.charCodeAt(i)) >>> 0;
  }
  return gidColorStyle((hash % 900) + 1);
}

function statusBadge(status) {
  if (status === 'reviewed') return 'badge-good';
  if (status === 'labeled') return 'badge-info';
  return 'badge-warn';
}

function fmtPct(v) {
  return v == null ? '—' : `${(Number(v) * 100).toFixed(1)}%`;
}

export function AnnotateAndTrainView({ run, availableCameras = [], onDatasetChanged }) {
  const toast = useToast();
  const [workspace, setWorkspace] = useState(null);
  const [loading, setLoading] = useState(true);

  const [filterStatus, setFilterStatus] = useState('all');
  const [sortBy, setSortBy] = useState('low_conf');
  const [selectedId, setSelectedId] = useState(null);

  // Canvas editing state
  const [boxes, setBoxes] = useState([]);
  const [imgStatus, setImgStatus] = useState('unlabeled');
  const [selectedBoxId, setSelectedBoxId] = useState(null);
  const [tool, setTool] = useState('select'); // select | draw | pan
  const [spacePan, setSpacePan] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [stageSize, setStageSize] = useState({ w: 800, h: 520 });
  const [dragState, setDragState] = useState(null);
  const [cursorPos, setCursorPos] = useState(null);
  const [showOverlay, setShowOverlay] = useState(true);
  const [lowConfThresh, setLowConfThresh] = useState(0.55);
  const [dropActive, setDropActive] = useState(false);
  const [idSearch, setIdSearch] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);

  // Undo / Redo + Autosave
  const [undoStack, setUndoStack] = useState([]);
  const [redoStack, setRedoStack] = useState([]);
  const [saveState, setSaveState] = useState('saved'); // saved | saving | error
  const [showShortcuts, setShowShortcuts] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [thumbPage, setThumbPage] = useState(0);
  const [thumbPageSize, setThumbPageSize] = useState(6);
  const [classPage, setClassPage] = useState(0);
  const [classPageSize, setClassPageSize] = useState(8);
  const [verPage, setVerPage] = useState(0);
  const [verPageSize, setVerPageSize] = useState(5);

  // Prelabel, Import, Export, Retrain
  const [importCam, setImportCam] = useState('');
  const [prelabelConf, setPrelabelConf] = useState(0.20);
  const [prelabeling, setPrelabeling] = useState(false);
  const [importing, setImporting] = useState(false);
  const [batchUpdating, setBatchUpdating] = useState(false);
  const [exportInfo, setExportInfo] = useState(null);
  const [trainEpochs, setTrainEpochs] = useState(12);
  const [trainLr, setTrainLr] = useState('0.000015');
  const [trainJob, setTrainJob] = useState(null);

  const stageRef = useRef(null);
  const fileInputRef = useRef(null);
  const saveTimerRef = useRef(null);
  const loadedImageRef = useRef(null);
  const boxesRef = useRef([]);
  const pendingSaveRef = useRef(null);

  const fetchState = useCallback(async (keepSelection = true) => {
    try {
      const data = await fetch('/api/annotate/state').then((r) => r.json());
      if (data.error) throw new Error(data.error);
      setWorkspace(data);
      setTrainJob(data.train_job || null);
      if (onDatasetChanged) onDatasetChanged(data.dataset);
      if (!keepSelection || !selectedId) {
        const imgs = data.images || [];
        if (imgs.length > 0 && !selectedId) setSelectedId(imgs[0].id);
      }
    } catch (e) {
      const msg = e?.message || 'Failed to load annotation workspace';
      if (msg.toLowerCase().includes('unknown api endpoint')) {
        toast.warning(
          'The running backend process is an older version without /api/annotate/* routes. Restart scripts/run_dashboard.py and reload.',
          'Backend Restart Required',
          10000
        );
      } else {
        toast.error(msg, 'Workspace Load Error');
      }
    } finally {
      setLoading(false);
    }
  }, [selectedId, onDatasetChanged, toast]);

  useEffect(() => {
    fetchState(false);
  }, []);

  // Poll training status cleanly and fire floating toast on completion/failure
  useEffect(() => {
    if (trainJob?.state !== 'running') return undefined;
    const t = setInterval(async () => {
      try {
        const j = await fetch('/api/annotate/train_status').then((r) => r.json());
        setTrainJob(j);
        if (j.state !== 'running') {
          fetchState(true);
          if (j.state === 'completed' && j.comparison) {
            if (j.comparison.promoted) {
              toast.success(
                `New checkpoint beat baseline (${fmtPct(j.comparison.old_score)} -> ${fmtPct(j.comparison.new_score)}) and replaced active weights.`,
                'Model Promoted'
              );
            } else {
              toast.warning(
                `Candidate did not beat active baseline (${fmtPct(j.comparison.new_score)} vs ${fmtPct(j.comparison.old_score)}). Kept existing weights.`,
                'Existing Model Kept'
              );
            }
          } else if (j.state === 'failed') {
            toast.error(j.error || 'Retraining job failed', 'Training Error');
          }
        }
      } catch {
        // ignore transient poll error
      }
    }, 1500);
    return () => clearInterval(t);
  }, [trainJob?.state, fetchState, toast]);

  // Sorted & filtered thumbnails (low-confidence first by default)
  const visibleImages = useMemo(() => {
    const items = [...(workspace?.images || [])];
    const filtered = filterStatus === 'all' ? items : items.filter((im) => im.status === filterStatus);
    filtered.sort((a, b) => {
      if (sortBy === 'low_conf') {
        const ca = a.min_conf ?? (a.status === 'unlabeled' ? -1 : 2);
        const cb = b.min_conf ?? (b.status === 'unlabeled' ? -1 : 2);
        if (ca !== cb) return ca - cb;
      } else if (sortBy === 'unlabeled') {
        const rank = { unlabeled: 0, labeled: 1, reviewed: 2 };
        if ((rank[a.status] ?? 9) !== (rank[b.status] ?? 9)) return (rank[a.status] ?? 9) - (rank[b.status] ?? 9);
      }
      return String(a.orig_name || a.filename).localeCompare(String(b.orig_name || b.filename));
    });
    return filtered;
  }, [workspace, filterStatus, sortBy]);

  const activeImage = useMemo(
    () => (workspace?.images || []).find((im) => im.id === selectedId) || null,
    [workspace, selectedId],
  );

  useEffect(() => {
    if (!selectedId && visibleImages.length > 0) {
      setSelectedId(visibleImages[0].id);
    } else if (selectedId && workspace?.images && !workspace.images.some((x) => x.id === selectedId)) {
      setSelectedId(visibleImages[0]?.id || null);
    }
  }, [visibleImages, selectedId, workspace]);

  // Measure responsive canvas container
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return undefined;
    const ro = new ResizeObserver((entries) => {
      for (const ent of entries) {
        const { width, height } = ent.contentRect;
        if (width > 60 && height > 60) setStageSize({ w: width, h: height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const persistSave = useCallback(async (imgId, nextBoxes, nextStatus) => {
    if (!imgId) return;
    if (pendingSaveRef.current?.imgId === imgId) pendingSaveRef.current = null;
    setSaveState('saving');
    try {
      const res = await fetch('/api/annotate/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: imgId, boxes: nextBoxes, status: nextStatus }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      setWorkspace((prev) => {
        if (!prev) return prev;
        const nextImgs = prev.images.map((im) => (im.id === imgId ? res.image : im));
        return {
          ...prev,
          images: nextImgs,
          ...(res.dataset ? { dataset: res.dataset } : {}),
          ...(res.known_ids ? { known_ids: res.known_ids } : {}),
        };
      });
      if (res.dataset && onDatasetChanged) onDatasetChanged(res.dataset);
      setSaveState('saved');
    } catch (e) {
      setSaveState('error');
      toast.error(e.message || 'Autosave request failed', 'Autosave Error');
    }
  }, [onDatasetChanged, toast]);

  // Load selected image boxes cleanly, flush any pending autosave first, & reset zoom/pan/undo
  useEffect(() => {
    if (!activeImage) {
      boxesRef.current = [];
      setBoxes([]);
      setSelectedBoxId(null);
      loadedImageRef.current = null;
      return;
    }
    if (loadedImageRef.current !== activeImage.id) {
      if (saveTimerRef.current) {
        clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      if (pendingSaveRef.current && pendingSaveRef.current.imgId !== activeImage.id) {
        const pending = pendingSaveRef.current;
        pendingSaveRef.current = null;
        persistSave(pending.imgId, pending.boxes, pending.status);
      }
      loadedImageRef.current = activeImage.id;
      const nextBoxes = activeImage.boxes || [];
      boxesRef.current = nextBoxes;
      setBoxes(nextBoxes);
      setImgStatus(activeImage.status || 'unlabeled');
      setSelectedBoxId(nextBoxes[0]?.id || null);
      setUndoStack([]);
      setRedoStack([]);
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setConfirmDelete(false);
      setSaveState('saved');
    }
  }, [activeImage, persistSave]);

  const [runCameras, setRunCameras] = useState([]);
  useEffect(() => {
    if (!run) {
      setRunCameras([]);
      return;
    }
    fetch('/api/runs')
      .then((r) => r.json())
      .then((d) => {
        const match = (d.runs || []).find((x) => x.name === run);
        setRunCameras(match?.cameras || []);
      })
      .catch(() => {});
  }, [run]);

  const fitGeo = useMemo(() => {
    if (!activeImage) return { scale: 1, ox: 0, oy: 0, baseScale: 1 };
    const pad = 28;
    const availW = Math.max(stageSize.w - pad * 2, 100);
    const availH = Math.max(stageSize.h - pad * 2, 100);
    const baseScale = Math.min(availW / Math.max(activeImage.width, 1), availH / Math.max(activeImage.height, 1));
    const scale = baseScale * zoom;
    const dispW = activeImage.width * scale;
    const dispH = activeImage.height * scale;
    const ox = (stageSize.w - dispW) / 2 + pan.x;
    const oy = (stageSize.h - dispH) / 2 + pan.y;
    return { scale, ox, oy, baseScale };
  }, [activeImage, stageSize, zoom, pan]);

  useEffect(() => {
    boxesRef.current = boxes;
  }, [boxes]);

  useEffect(() => () => {
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (pendingSaveRef.current) {
      const p = pendingSaveRef.current;
      pendingSaveRef.current = null;
      persistSave(p.imgId, p.boxes, p.status);
    }
  }, [persistSave]);

  const scheduleAutosave = useCallback((nextBoxes, nextStatus, immediate = false) => {
    if (!activeImage) return;
    const targetStatus = nextStatus ?? (nextBoxes.length > 0 && imgStatus === 'unlabeled' ? 'labeled' : imgStatus);
    if (targetStatus !== imgStatus) setImgStatus(targetStatus);
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (immediate) {
      pendingSaveRef.current = null;
      persistSave(activeImage.id, nextBoxes, targetStatus);
    } else {
      setSaveState('saving');
      const imgId = activeImage.id;
      pendingSaveRef.current = { imgId, boxes: nextBoxes, status: targetStatus };
      saveTimerRef.current = setTimeout(() => {
        saveTimerRef.current = null;
        pendingSaveRef.current = null;
        persistSave(imgId, nextBoxes, targetStatus);
      }, 320);
    }
  }, [activeImage, imgStatus, persistSave]);

  const commitBoxes = useCallback((nextBoxes, nextStatus = null, pushUndo = true) => {
    if (pushUndo) {
      setUndoStack((prev) => [...prev.slice(-39), boxesRef.current]);
      setRedoStack([]);
    }
    boxesRef.current = nextBoxes;
    setBoxes(nextBoxes);
    scheduleAutosave(nextBoxes, nextStatus, false);
  }, [scheduleAutosave]);

  const handleUndo = useCallback(() => {
    if (!undoStack.length) return;
    const prevBoxes = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, boxesRef.current]);
    setUndoStack((u) => u.slice(0, -1));
    boxesRef.current = prevBoxes;
    setBoxes(prevBoxes);
    scheduleAutosave(prevBoxes, null, false);
  }, [undoStack, scheduleAutosave]);

  const handleRedo = useCallback(() => {
    if (!redoStack.length) return;
    const nextBoxes = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, boxesRef.current]);
    setRedoStack((r) => r.slice(0, -1));
    boxesRef.current = nextBoxes;
    setBoxes(nextBoxes);
    scheduleAutosave(nextBoxes, null, false);
  }, [redoStack, scheduleAutosave]);

  const quickKnownIds = useMemo(() => (workspace?.known_ids || []).slice(0, 9), [workspace]);

  const filteredKnownIds = useMemo(() => {
    const all = workspace?.known_ids || [];
    const q = idSearch.trim().toLowerCase();
    if (!q) return all;
    return all.filter((id) => id.toLowerCase().includes(q));
  }, [workspace, idSearch]);

  const duplicateSelectedBox = useCallback(() => {
    if (!activeImage || !selectedBoxId) return;
    const src = boxes.find((b) => b.id === selectedBoxId);
    if (!src) return;
    const W = activeImage.width;
    const H = activeImage.height;
    const bw = src.x2 - src.x1;
    const bh = src.y2 - src.y1;
    const ox = Math.min(18, Math.max(0, W - src.x2));
    const oy = Math.min(18, Math.max(0, H - src.y2));
    const nx1 = Math.max(0, Math.min(W - bw, src.x1 + ox));
    const ny1 = Math.max(0, Math.min(H - bh, src.y1 + oy));
    const dup = {
      ...src,
      id: `box_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 5)}`,
      x1: +nx1.toFixed(1),
      y1: +ny1.toFixed(1),
      x2: +(nx1 + bw).toFixed(1),
      y2: +(ny1 + bh).toFixed(1),
      conf: 1.0,
      source: 'human',
    };
    const next = [...boxes, dup];
    setSelectedBoxId(dup.id);
    commitBoxes(next);
  }, [activeImage, selectedBoxId, boxes, commitBoxes]);

  const clonePrevFrameBoxes = useCallback(() => {
    if (!activeImage || visibleImages.length < 2) return;
    const idx = visibleImages.findIndex((x) => x.id === activeImage.id);
    const prevImg = idx > 0 ? visibleImages[idx - 1] : null;
    if (!prevImg || !(prevImg.boxes || []).length) {
      toast.warning('No boxes available on the previous image to copy.', 'Nothing to Copy');
      return;
    }
    const sx = activeImage.width / Math.max(prevImg.width || activeImage.width, 1);
    const sy = activeImage.height / Math.max(prevImg.height || activeImage.height, 1);
    const cloned = (prevImg.boxes || []).map((b, i) => ({
      ...b,
      id: `box_${Date.now().toString(36)}_${i}`,
      x1: +(b.x1 * sx).toFixed(1),
      y1: +(b.y1 * sy).toFixed(1),
      x2: +(b.x2 * sx).toFixed(1),
      y2: +(b.y2 * sy).toFixed(1),
      conf: 1.0,
      source: 'human',
    }));
    const next = [...boxes, ...cloned];
    setSelectedBoxId(cloned[0]?.id || selectedBoxId);
    commitBoxes(next);
    toast.info(`Copied ${cloned.length} box(es) from previous frame.`, 'Boxes Cloned');
  }, [activeImage, visibleImages, boxes, selectedBoxId, commitBoxes, toast]);

  const jumpNextUnlabeled = useCallback((excludeId = null) => {
    if (!visibleImages.length) return false;
    const idx = visibleImages.findIndex((x) => x.id === (excludeId || selectedId));
    const ordered = idx >= 0
      ? [...visibleImages.slice(idx + 1), ...visibleImages.slice(0, idx)]
      : visibleImages;
    const target = ordered.find((im) => im.id !== excludeId && (im.status === 'unlabeled' || (im.min_conf != null && im.min_conf < lowConfThresh)));
    if (target) {
      setSelectedId(target.id);
      return true;
    }
    if (ordered.length > 0 && ordered[0].id !== excludeId) {
      setSelectedId(ordered[0].id);
      return true;
    }
    return false;
  }, [visibleImages, selectedId, lowConfThresh]);

  const approveAndAdvance = useCallback(() => {
    if (!activeImage) return;
    setImgStatus('reviewed');
    scheduleAutosave(boxes, 'reviewed', true);
    const moved = jumpNextUnlabeled(activeImage.id);
    toast.success(moved ? 'Reviewed & jumped to next frame.' : 'Frame marked reviewed.', 'Reviewed');
  }, [activeImage, boxes, scheduleAutosave, jumpNextUnlabeled, toast]);

  const nudgeSelectedBox = useCallback((dx, dy) => {
    if (!activeImage || !selectedBoxId) return;
    const W = activeImage.width;
    const H = activeImage.height;
    const next = boxes.map((b) => {
      if (b.id !== selectedBoxId) return b;
      const bw = b.x2 - b.x1;
      const bh = b.y2 - b.y1;
      const nx1 = Math.max(0, Math.min(W - bw, b.x1 + dx));
      const ny1 = Math.max(0, Math.min(H - bh, b.y1 + dy));
      return { ...b, x1: +nx1.toFixed(1), y1: +ny1.toFixed(1), x2: +(nx1 + bw).toFixed(1), y2: +(ny1 + bh).toFixed(1), source: 'human' };
    });
    commitBoxes(next);
  }, [activeImage, selectedBoxId, boxes, commitBoxes]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable) return;
      if ((tag === 'button' || tag === 'a') && (e.key === 'Enter' || e.code === 'Space')) return;
      if (e.code === 'Space') {
        e.preventDefault();
        setSpacePan(true);
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        duplicateSelectedBox();
        return;
      }
      const k = e.key.toLowerCase();
      if (e.key === 'Escape' && isFullscreen) {
        setIsFullscreen(false);
        return;
      }
      if ((e.shiftKey || e.altKey) && selectedBoxId && ['arrowup', 'arrowdown', 'arrowleft', 'arrowright'].includes(k)) {
        e.preventDefault();
        const step = e.shiftKey ? 8 : 1;
        nudgeSelectedBox(
          k === 'arrowleft' ? -step : k === 'arrowright' ? step : 0,
          k === 'arrowup' ? -step : k === 'arrowdown' ? step : 0
        );
        return;
      }
      if (k === 'f') setIsFullscreen((v) => !v);
      else if (k === 'v') setTool('select');
      else if (k === 'n') setTool('draw');
      else if (k === 'h') setTool('pan');
      else if (k === 'o') setShowOverlay((v) => !v);
      else if (k === 'u') {
        e.preventDefault();
        jumpNextUnlabeled();
      } else if (e.key === 'Enter' && activeImage) {
        e.preventDefault();
        approveAndAdvance();
      }
      else if (k === '=' || k === '+') setZoom((z) => Math.min(6, +(z * 1.2).toFixed(2)));
      else if (k === '-') setZoom((z) => Math.max(0.25, +(z / 1.2).toFixed(2)));
      else if (k === '0') { setZoom(1); setPan({ x: 0, y: 0 }); }
      else if ((k === 'delete' || k === 'backspace') && selectedBoxId) {
        e.preventDefault();
        const next = boxes.filter((b) => b.id !== selectedBoxId);
        setSelectedBoxId(next[0]?.id || null);
        commitBoxes(next);
      } else if (k === 's' && activeImage) {
        e.preventDefault();
        setImgStatus('reviewed');
        scheduleAutosave(boxes, 'reviewed', true);
      } else if ((e.key === 'ArrowRight' || e.key === ']') && visibleImages.length > 0) {
        const idx = visibleImages.findIndex((x) => x.id === selectedId);
        if (idx >= 0 && idx + 1 < visibleImages.length) setSelectedId(visibleImages[idx + 1].id);
      } else if ((e.key === 'ArrowLeft' || e.key === '[') && visibleImages.length > 0) {
        const idx = visibleImages.findIndex((x) => x.id === selectedId);
        if (idx > 0) setSelectedId(visibleImages[idx - 1].id);
      } else if (/^[1-9]$/.test(k) && selectedBoxId) {
        const pid = quickKnownIds[Number(k) - 1];
        if (pid) {
          const next = boxes.map((b) => (b.id === selectedBoxId ? { ...b, person_id: pid, source: 'human' } : b));
          commitBoxes(next);
        }
      }
    };
    const onKeyUp = (e) => {
      if (e.code === 'Space') setSpacePan(false);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [boxes, selectedBoxId, activeImage, selectedId, visibleImages, quickKnownIds, isFullscreen, commitBoxes, handleUndo, handleRedo, scheduleAutosave, duplicateSelectedBox, jumpNextUnlabeled, approveAndAdvance, nudgeSelectedBox]);

  const clientToImg = (clientX, clientY) => {
    const rect = stageRef.current.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    return {
      ix: (sx - fitGeo.ox) / fitGeo.scale,
      iy: (sy - fitGeo.oy) / fitGeo.scale,
      sx,
      sy,
    };
  };

  const onStageMouseDown = (e) => {
    if (!activeImage) return;
    if (document.activeElement && ['BUTTON', 'A'].includes(document.activeElement.tagName)) {
      document.activeElement.blur();
    }
    if (e.button === 1 || tool === 'pan' || spacePan) {
      e.preventDefault();
      setDragState({ mode: 'pan', startX: e.clientX, startY: e.clientY, origPan: { ...pan } });
      return;
    }
    if (tool === 'draw' && e.button === 0) {
      const { ix, iy } = clientToImg(e.clientX, e.clientY);
      const W = activeImage.width;
      const H = activeImage.height;
      if (ix < 0 || iy < 0 || ix > W || iy > H) return;
      setDragState({
        mode: 'draw',
        startX: ix,
        startY: iy,
        curX: ix,
        curY: iy,
        snapshot: boxes,
      });
    }
  };

  const onBoxMouseDown = (e, box, handle = null) => {
    e.stopPropagation();
    if (document.activeElement && ['BUTTON', 'A'].includes(document.activeElement.tagName)) {
      document.activeElement.blur();
    }
    if (tool === 'pan' || spacePan) {
      setDragState({ mode: 'pan', startX: e.clientX, startY: e.clientY, origPan: { ...pan } });
      return;
    }
    if (tool === 'draw') return;
    setSelectedBoxId(box.id);
    const { ix, iy } = clientToImg(e.clientX, e.clientY);
    setDragState({
      mode: handle ? 'resize' : 'move',
      handle,
      boxId: box.id,
      startX: ix,
      startY: iy,
      origBox: { ...box },
      snapshot: boxes,
      moved: false,
    });
  };

  const onStageMouseMove = (e) => {
    if (!activeImage) return;
    const coords = clientToImg(e.clientX, e.clientY);
    const W = activeImage.width;
    const H = activeImage.height;
    setCursorPos({
      sx: coords.sx,
      sy: coords.sy,
      ix: Math.max(0, Math.min(W, coords.ix)),
      iy: Math.max(0, Math.min(H, coords.iy)),
      inside: coords.ix >= 0 && coords.ix <= W && coords.iy >= 0 && coords.iy <= H,
    });
    if (!dragState) return;
    if (dragState.mode === 'pan') {
      setPan({
        x: dragState.origPan.x + (e.clientX - dragState.startX),
        y: dragState.origPan.y + (e.clientY - dragState.startY),
      });
      return;
    }
    const { ix, iy } = coords;
    if (dragState.mode === 'draw') {
      setDragState((d) => ({ ...d, curX: Math.max(0, Math.min(W, ix)), curY: Math.max(0, Math.min(H, iy)) }));
      return;
    }
    const dx = ix - dragState.startX;
    const dy = iy - dragState.startY;
    const o = dragState.origBox;
    if (dragState.mode === 'move') {
      const bw = o.x2 - o.x1;
      const bh = o.y2 - o.y1;
      const nx1 = Math.max(0, Math.min(W - bw, o.x1 + dx));
      const ny1 = Math.max(0, Math.min(H - bh, o.y1 + dy));
      setDragState((d) => ({ ...d, moved: true }));
      setBoxes((prev) => {
        const next = prev.map((b) => (b.id === o.id ? { ...b, x1: +nx1.toFixed(1), y1: +ny1.toFixed(1), x2: +(nx1 + bw).toFixed(1), y2: +(ny1 + bh).toFixed(1), source: 'human' } : b));
        boxesRef.current = next;
        return next;
      });
      return;
    }
    if (dragState.mode === 'resize') {
      let { x1, y1, x2, y2 } = o;
      const h = dragState.handle;
      if (h.includes('w')) x1 = Math.max(0, Math.min(x2 - 8, o.x1 + dx));
      if (h.includes('e')) x2 = Math.min(W, Math.max(x1 + 8, o.x2 + dx));
      if (h.includes('n')) y1 = Math.max(0, Math.min(y2 - 8, o.y1 + dy));
      if (h.includes('s')) y2 = Math.min(H, Math.max(y1 + 8, o.y2 + dy));
      setDragState((d) => ({ ...d, moved: true }));
      setBoxes((prev) => {
        const next = prev.map((b) => (b.id === o.id ? { ...b, x1: +x1.toFixed(1), y1: +y1.toFixed(1), x2: +x2.toFixed(1), y2: +y2.toFixed(1), source: 'human' } : b));
        boxesRef.current = next;
        return next;
      });
    }
  };

  const onStageMouseUp = () => {
    if (!dragState) return;
    if (dragState.mode === 'draw') {
      const x1 = Math.min(dragState.startX, dragState.curX);
      const y1 = Math.min(dragState.startY, dragState.curY);
      const x2 = Math.max(dragState.startX, dragState.curX);
      const y2 = Math.max(dragState.startY, dragState.curY);
      if (x2 - x1 >= 8 && y2 - y1 >= 8) {
        const nb = {
          id: `box_${Date.now().toString(36)}`,
          x1: +x1.toFixed(1),
          y1: +y1.toFixed(1),
          x2: +x2.toFixed(1),
          y2: +y2.toFixed(1),
          label: 'person',
          person_id: '',
          conf: 1.0,
          source: 'human',
        };
        const next = [...boxesRef.current, nb];
        setSelectedBoxId(nb.id);
        setUndoStack((u) => [...u.slice(-39), dragState.snapshot]);
        setRedoStack([]);
        boxesRef.current = next;
        setBoxes(next);
        scheduleAutosave(next, null, false);
        setTool('select');
      }
    } else if ((dragState.mode === 'move' || dragState.mode === 'resize') && dragState.moved) {
      setUndoStack((u) => [...u.slice(-39), dragState.snapshot]);
      setRedoStack([]);
      scheduleAutosave(boxesRef.current, null, false);
    }
    setDragState(null);
  };

  const handleBulkFiles = async (fileList) => {
    const arr = Array.from(fileList || []).filter((f) => /\.(jpe?g|png)$/i.test(f.name));
    if (!arr.length) {
      toast.warning('Drop or select valid JPG or PNG images to upload.', 'Unsupported File Format');
      return;
    }
    const readAsUrl = (file) => new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve({ filename: file.name, data_url: fr.result });
      fr.onerror = reject;
      fr.readAsDataURL(file);
    });
    try {
      const selectedFiles = arr.slice(0, 60);
      const allAdded = [];
      let lastRes = null;
      for (let i = 0; i < selectedFiles.length; i += 4) {
        const chunk = await Promise.all(selectedFiles.slice(i, i + 4).map(readAsUrl));
        const res = await fetch('/api/annotate/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ files: chunk }),
        }).then((r) => r.json());
        if (res.error) throw new Error(res.error);
        lastRes = res;
        if (res.added?.length) allAdded.push(...res.added);
      }
      if (lastRes?.dataset && onDatasetChanged) onDatasetChanged(lastRes.dataset);
      toast.success(`Added ${allAdded.length} image(s) to annotation queue.`, 'Images Uploaded');
      setFilterStatus('all');
      setThumbPage(0);
      await fetchState(true);
      if (allAdded[0]?.id) setSelectedId(allAdded[0].id);
    } catch (e) {
      toast.error(e.message || 'Upload failed', 'Upload Error');
    }
  };

  const onStageWheel = (e) => {
    e.preventDefault();
    if (!activeImage || !stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const ix = (sx - fitGeo.ox) / fitGeo.scale;
    const iy = (sy - fitGeo.oy) / fitGeo.scale;
    const factor = e.deltaY < 0 ? 1.14 : 0.88;
    const nextZoom = Math.max(0.25, Math.min(6, +(zoom * factor).toFixed(3)));
    const nextScale = fitGeo.baseScale * nextZoom;
    const nextDispW = activeImage.width * nextScale;
    const nextDispH = activeImage.height * nextScale;
    const baseOx = (stageSize.w - nextDispW) / 2;
    const baseOy = (stageSize.h - nextDispH) / 2;
    setZoom(nextZoom);
    setPan({
      x: sx - ix * nextScale - baseOx,
      y: sy - iy * nextScale - baseOy,
    });
  };

  const handleImportFromRun = async () => {
    if (!run) return;
    setImporting(true);
    try {
      const res = await fetch(`/api/annotate/import_run?run=${encodeURIComponent(run)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera: importCam || null, limit: 8, low_conf_first: true }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      const count = res.added?.length || 0;
      if (count === 0) {
        toast.warning(`No additional unseen hard frames found in ${run}.`, 'No New Frames');
      } else {
        toast.info(`Imported ${count} lowest-confidence frame(s) from ${importCam || 'all cameras'} in ${run} for review.`, 'Hard Frames Imported');
        setFilterStatus('all');
        setThumbPage(0);
      }
      if (res.dataset && onDatasetChanged) onDatasetChanged(res.dataset);
      await fetchState(true);
      if (res.added?.[0]?.id) setSelectedId(res.added[0].id);
    } catch (e) {
      toast.error(e.message || 'Failed to import run frames', 'Import Failed');
    } finally {
      setImporting(false);
    }
  };

  const handlePrelabel = async (allUnlabeled) => {
    setPrelabeling(true);
    try {
      const payload = allUnlabeled
        ? { match_reid: true, conf_thresh: prelabelConf }
        : { image_ids: [activeImage?.id].filter(Boolean), match_reid: true, conf_thresh: prelabelConf };
      const res = await fetch('/api/annotate/prelabel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      const updated = res.updated || [];
      const lowBoxes = updated.reduce(
        (acc, im) => acc + (im.boxes || []).filter((b) => (b.conf ?? 1) < lowConfThresh).length,
        0
      );
      if (lowBoxes > 0) {
        toast.warning(
          `Pre-labeled ${updated.length} frame(s). ${lowBoxes} low-confidence box(es) < ${Math.round(lowConfThresh * 100)}% sorted to top for review.`,
          'Low Confidence Boxes Detected'
        );
      } else {
        toast.success(`Pre-labeled ${updated.length} frame(s) with YOLO11 + OSNet-AIN.`, 'Pre-Label Complete');
      }
      loadedImageRef.current = null;
      await fetchState(true);
    } catch (e) {
      toast.error(e.message || 'Model pre-labeling failed', 'Pre-Label Error');
    } finally {
      setPrelabeling(false);
    }
  };

  const handleBatchStatus = async (targetStatus) => {
    const ids = visibleImages.filter((im) => im.status !== targetStatus).map((im) => im.id);
    if (!ids.length) return;
    setBatchUpdating(true);
    try {
      const res = await fetch('/api/annotate/batch_status', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_ids: ids, status: targetStatus }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      toast.success(`Marked ${res.updated?.length || 0} queued frame(s) as ${targetStatus}.`, 'Batch Updated');
      loadedImageRef.current = null;
      await fetchState(true);
    } catch (e) {
      toast.error(e.message || 'Batch status update failed', 'Batch Error');
    } finally {
      setBatchUpdating(false);
    }
  };

  const handleExport = async (fmt) => {
    try {
      const res = await fetch('/api/annotate/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ format: fmt }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      setExportInfo(res.export);
      toast.success(`Exported ${fmt.toUpperCase()} dataset to ${res.export.path}`, 'Dataset Exported');
      fetchState(true);
    } catch (e) {
      toast.error(e.message || 'Export failed', 'Export Error');
    }
  };

  const handleDownloadZip = async (fmt) => {
    try {
      const resp = await fetch(`/api/annotate/download?format=${encodeURIComponent(fmt)}`);
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `Export failed (HTTP ${resp.status})`);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `opticid_${fmt}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      toast.success(`Downloaded ${fmt.toUpperCase()} ZIP archive.`, 'ZIP Downloaded');
    } catch (e) {
      toast.error(e.message || 'ZIP download failed', 'Download Error');
    }
  };

  const handleRetrain = async () => {
    try {
      const res = await fetch('/api/annotate/retrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ epochs: Number(trainEpochs) || 12, lr: Number(trainLr) || 1.5e-5 }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      setTrainJob(res.job);
      toast.info(`Started Re-ID training (${trainEpochs} epochs, lr=${trainLr}) + test validation.`, 'Retraining Started');
    } catch (e) {
      toast.error(e.message || 'Failed to launch retraining', 'Training Start Failed');
    }
  };

  const handleDeleteImage = async () => {
    if (!activeImage) return;
    if (saveTimerRef.current) {
      clearTimeout(saveTimerRef.current);
      saveTimerRef.current = null;
    }
    if (pendingSaveRef.current?.imgId === activeImage.id) pendingSaveRef.current = null;
    try {
      const deletedName = activeImage.orig_name || activeImage.filename;
      const res = await fetch('/api/annotate/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: activeImage.id }),
      }).then((r) => r.json());
      if (res.error) throw new Error(res.error);
      loadedImageRef.current = null;
      setSelectedId(null);
      toast.info(`Removed ${deletedName} from annotation workspace.`, 'Image Deleted');
      await fetchState(false);
    } catch (e) {
      toast.error(e.message || 'Failed to delete image', 'Delete Failed');
    } finally {
      setConfirmDelete(false);
    }
  };

  const selectedBox = boxes.find((b) => b.id === selectedBoxId) || null;
  const ds = workspace?.dataset;
  const progress = ds?.annotation_progress || { total: 0, unlabeled: 0, labeled: 0, reviewed: 0, boxes: 0 };

  if (loading) {
    return (
      <div className="card">
        <div className="card-sub">Loading Annotation &amp; Training Studio...</div>
      </div>
    );
  }

    const pagedThumbs = visibleImages.slice(thumbPage * thumbPageSize, (thumbPage + 1) * thumbPageSize);
    const allClasses = ds?.class_balance || [];
    const pagedClasses = allClasses.slice(classPage * classPageSize, (classPage + 1) * classPageSize);
    const allVersions = (ds?.model_versions || []).slice().reverse();
    const pagedVersions = allVersions.slice(verPage * verPageSize, (verPage + 1) * verPageSize);
    const totImgs = Math.max(progress.total, 1);
    const revPct = (progress.reviewed / totImgs) * 100;
    const labPct = (progress.labeled / totImgs) * 100;
    const unlabPct = (progress.unlabeled / totImgs) * 100;

  return (
    <div className={`studio-shell ${isFullscreen ? 'fullscreen' : ''}`}>
      {/* Top Dataset Progress & Actions Bar */}
      <div className="card" style={{ padding: '10px 14px', display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
            <span className="badge badge-info tnum">{progress.total} Images</span>
            <span className="badge badge-warn tnum">{progress.unlabeled} Unlabeled</span>
            <span className="badge badge-outline tnum">{progress.labeled} Labeled</span>
            <span className="badge badge-good tnum">{progress.reviewed} Reviewed</span>
            <span className="badge tnum">{progress.boxes} Boxes</span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              multiple
              style={{ display: 'none' }}
              onChange={(e) => { handleBulkFiles(e.target.files); e.target.value = ''; }}
            />
            <button className="btn btn-primary btn-sm" onClick={() => fileInputRef.current?.click()}>
              <Upload size={13} /> Bulk Upload Images
            </button>
            {runCameras.length > 0 && (
              <select
                className="select"
                style={{ height: 30, fontSize: 12 }}
                value={importCam}
                onChange={(e) => setImportCam(e.target.value)}
                title="Camera source for importing hard frames"
              >
                <option value="">All Cameras</option>
                {runCameras.map((c) => <option key={c} value={c}>{c}</option>)}
              </select>
            )}
            <button className="btn btn-sm" onClick={handleImportFromRun} disabled={importing || !run}>
              <FolderInput size={13} /> {importing ? 'Importing...' : `Import Hard Frames (${run || '—'})`}
            </button>
            <select
              className="select mono"
              style={{ height: 30, fontSize: 11.5 }}
              value={prelabelConf}
              onChange={(e) => setPrelabelConf(Number(e.target.value))}
              title="Pre-label detector confidence floor"
            >
              <option value={0.15}>Det &ge; 15%</option>
              <option value={0.20}>Det &ge; 20%</option>
              <option value={0.30}>Det &ge; 30%</option>
              <option value={0.45}>Det &ge; 45%</option>
            </select>
            <button className="btn btn-sm" onClick={() => handlePrelabel(true)} disabled={prelabeling || progress.total === 0}>
              <Sparkles size={13} /> {prelabeling ? 'Pre-labeling...' : 'Pre-label All Unlabeled'}
            </button>
            <button
              className={`btn btn-sm ${isFullscreen ? 'btn-primary' : ''}`}
              onClick={() => setIsFullscreen((v) => !v)}
              title="Toggle Fullscreen Canvas (F / Esc)"
            >
              {isFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
              <span>{isFullscreen ? 'Exit Fullscreen' : 'Fullscreen Canvas (F)'}</span>
            </button>
          </div>
        </div>
        {progress.total > 0 && (
          <div className="studio-progress-stack" title={`Reviewed ${progress.reviewed} · Labeled ${progress.labeled} · Unlabeled ${progress.unlabeled}`}>
            <div style={{ width: `${revPct}%`, background: 'var(--c-emerald)' }} />
            <div style={{ width: `${labPct}%`, background: 'var(--ink)' }} />
            <div style={{ width: `${unlabPct}%`, background: 'var(--c-amber)' }} />
          </div>
        )}
      </div>

      {/* Main Studio Workbench (Wide Center Canvas + Right Label Inspector) */}
      <div className="studio-grid">
        {/* Center: Interactive Canvas */}
        <div className="card studio-canvas-card">
          <div className="studio-toolbar">
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
              <div className="seg-control">
                <button type="button" className={`seg-btn ${tool === 'select' ? 'active' : ''}`} onClick={() => setTool('select')} title="Select / Move / Resize (V)">
                  <MousePointer size={13} /> Select (V)
                </button>
                <button type="button" className={`seg-btn ${tool === 'draw' ? 'active' : ''}`} onClick={() => setTool('draw')} title="Draw New Box (N)">
                  <Square size={13} /> Draw (N)
                </button>
                <button type="button" className={`seg-btn ${tool === 'pan' || spacePan ? 'active' : ''}`} onClick={() => setTool('pan')} title="Pan Canvas (H or Space+Drag)">
                  <Hand size={13} /> Pan (H)
                </button>
              </div>
              <button className="btn btn-sm" onClick={clonePrevFrameBoxes} disabled={!activeImage} title="Copy boxes from previous frame in queue">
                <Copy size={13} /> Copy Prev
              </button>
              <button className="btn btn-sm" onClick={() => jumpNextUnlabeled()} disabled={visibleImages.length < 2} title="Jump to next unlabeled / low-confidence frame (U)">
                <SkipForward size={13} /> Next Unlabeled (U)
              </button>
            </div>

            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
              <button className="btn btn-sm" onClick={handleUndo} disabled={!undoStack.length} title="Undo (Cmd/Ctrl+Z)"><Undo2 size={13} /></button>
              <button className="btn btn-sm" onClick={handleRedo} disabled={!redoStack.length} title="Redo (Cmd/Ctrl+Shift+Z)"><Redo2 size={13} /></button>
              <button className="btn btn-sm" onClick={() => setZoom((z) => Math.max(0.25, +(z / 1.2).toFixed(2)))} title="Zoom Out (-)"><ZoomOut size={13} /></button>
              <span className="mono tnum" style={{ fontSize: 11, minWidth: 42, textAlign: 'center' }}>{Math.round(zoom * 100)}%</span>
              <button className="btn btn-sm" onClick={() => setZoom((z) => Math.min(6, +(z * 1.2).toFixed(2)))} title="Zoom In (+)"><ZoomIn size={13} /></button>
              <button className="btn btn-sm" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }} title="Reset View (0)">Fit</button>
              <button
                className={`btn btn-sm ${!showOverlay ? 'btn-primary' : ''}`}
                onClick={() => setShowOverlay((v) => !v)}
                title="Toggle Box Overlays (O)"
              >
                {showOverlay ? <Eye size={13} /> : <EyeOff size={13} />}
              </button>
              <button
                className="btn btn-primary btn-sm"
                disabled={!activeImage}
                onClick={approveAndAdvance}
                title="Mark Reviewed & Advance to Next Unlabeled (Enter / S)"
              >
                <CheckCircle2 size={13} /> Approve &amp; Next (Enter)
              </button>
              <button className="btn btn-sm" onClick={() => setShowShortcuts((s) => !s)} title="Keyboard Shortcuts">
                <Keyboard size={13} />
              </button>
              <button className="btn btn-sm" onClick={() => setIsFullscreen((v) => !v)} title="Fullscreen Canvas (F)">
                {isFullscreen ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
              </button>
              <span className={`badge ${saveState === 'error' ? 'badge-danger' : saveState === 'saving' ? 'badge-warn' : ''}`}>
                <Save size={11} /> {saveState === 'saving' ? 'Saving...' : saveState === 'error' ? 'Save Error' : 'Autosaved'}
              </span>
            </div>
          </div>

          {showShortcuts && (
            <div className="shortcut-bar">
              <span><b>V</b> Select</span>
              <span><b>N</b> Draw Box</span>
              <span><b>H / Space</b> Pan</span>
              <span><b>Wheel / +- / 0</b> Cursor Zoom / Fit</span>
              <span><b>O</b> Toggle Overlay</span>
              <span><b>Cmd+D</b> Duplicate Box</span>
              <span><b>Shift/Alt+Arrows</b> Nudge 8/1px</span>
              <span><b>Cmd+Z / Shift+Z</b> Undo / Redo</span>
              <span><b>Del</b> Delete Box</span>
              <span><b>U / [ / ]</b> Next Unlabeled / Prev / Next</span>
              <span><b>Enter / S</b> Approve &amp; Next / Reviewed</span>
              <span><b>1–9</b> Assign Quick ID</span>
            </div>
          )}

          <div
            ref={stageRef}
            className={`studio-viewport ${dropActive ? 'drop-active' : ''}`}
            style={{ cursor: tool === 'pan' || spacePan ? 'grab' : tool === 'draw' ? 'crosshair' : 'default' }}
            onMouseDown={onStageMouseDown}
            onMouseMove={onStageMouseMove}
            onMouseUp={onStageMouseUp}
            onMouseLeave={() => { setCursorPos(null); onStageMouseUp(); }}
            onWheel={onStageWheel}
            onDragOver={(e) => { e.preventDefault(); setDropActive(true); }}
            onDragLeave={() => setDropActive(false)}
            onDrop={(e) => { e.preventDefault(); setDropActive(false); handleBulkFiles(e.dataTransfer.files); }}
          >
            {!activeImage ? (
              <div className="empty-box" style={{ height: '100%' }}>
                <ImagePlus size={28} />
                <div>Select an image below or drag &amp; drop / import frames here to begin annotating.</div>
              </div>
            ) : (
              <>
                <img
                  src={`/api/annotate/image?id=${encodeURIComponent(activeImage.id)}`}
                  alt={activeImage.orig_name}
                  draggable={false}
                  style={{
                    position: 'absolute',
                    left: fitGeo.ox,
                    top: fitGeo.oy,
                    width: activeImage.width * fitGeo.scale,
                    height: activeImage.height * fitGeo.scale,
                    userSelect: 'none',
                    pointerEvents: 'none',
                    borderRadius: 2,
                  }}
                />
                {showOverlay && [...boxes].sort((a, b) => {
                  if (a.id === selectedBoxId) return 1;
                  if (b.id === selectedBoxId) return -1;
                  const areaA = Math.max(1, (a.x2 - a.x1) * (a.y2 - a.y1));
                  const areaB = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
                  return areaB - areaA;
                }).map((b) => {
                  const isSel = b.id === selectedBoxId;
                  const low = b.source === 'model' && (b.conf ?? 1) < lowConfThresh;
                  const pStyle = low
                    ? { background: '#f59e0b', color: '#09090b', borderColor: '#f59e0b' }
                    : personColorStyle(b.person_id);
                  const borderColor = pStyle.background;
                  return (
                    <div
                      key={b.id}
                      onMouseDown={(e) => onBoxMouseDown(e, b, null)}
                      style={{
                        position: 'absolute',
                        left: fitGeo.ox + b.x1 * fitGeo.scale,
                        top: fitGeo.oy + b.y1 * fitGeo.scale,
                        width: Math.max(2, (b.x2 - b.x1) * fitGeo.scale),
                        height: Math.max(2, (b.y2 - b.y1) * fitGeo.scale),
                        border: `${isSel ? 2.5 : 1.75}px ${b.source === 'model' ? 'dashed' : 'solid'} ${borderColor}`,
                        boxShadow: isSel ? '0 0 0 1px rgba(255,255,255,0.85), 0 0 10px rgba(0,0,0,0.35)' : undefined,
                        background: isSel ? 'rgba(255, 255, 255, 0.10)' : 'transparent',
                        cursor: tool === 'select' ? 'move' : undefined,
                        boxSizing: 'border-box',
                      }}
                    >
                      <div
                        className="bbox-tag"
                        style={{ background: pStyle.background, color: pStyle.color }}
                      >
                        {b.person_id || b.label || 'person'}
                        {b.source === 'model' && b.conf != null ? ` ${(b.conf * 100).toFixed(0)}%` : ''}
                      </div>
                      {isSel && tool === 'select' && HANDLES.map((h) => (
                        <div
                          key={h}
                          onMouseDown={(e) => onBoxMouseDown(e, b, h)}
                          className={`bbox-handle handle-${h}`}
                        />
                      ))}
                    </div>
                  );
                })}
                {tool === 'draw' && cursorPos?.inside && !spacePan && (
                  <>
                    <div className="crosshair-x" style={{ top: cursorPos.sy }} />
                    <div className="crosshair-y" style={{ left: cursorPos.sx }} />
                  </>
                )}
                {cursorPos?.inside && (
                  <div className="canvas-hud mono tnum">
                    {activeImage.width}×{activeImage.height} · x:{Math.round(cursorPos.ix)} y:{Math.round(cursorPos.iy)}
                  </div>
                )}
                {dragState?.mode === 'draw' && (
                  <div
                    style={{
                      position: 'absolute',
                      left: fitGeo.ox + Math.min(dragState.startX, dragState.curX) * fitGeo.scale,
                      top: fitGeo.oy + Math.min(dragState.startY, dragState.curY) * fitGeo.scale,
                      width: Math.abs(dragState.curX - dragState.startX) * fitGeo.scale,
                      height: Math.abs(dragState.curY - dragState.startY) * fitGeo.scale,
                      border: '2px dashed #10b981',
                      background: 'rgba(16, 185, 129, 0.14)',
                      pointerEvents: 'none',
                    }}
                  />
                )}
              </>
            )}
          </div>
        </div>

        {/* Right: Focused Label & Box Inspector */}
        <div className="card studio-inspector-card">
          <div className="card-header" style={{ marginBottom: 4 }}>
            <h3 className="card-title">Label Inspector</h3>
            {activeImage && (
              confirmDelete ? (
                <div style={{ display: 'flex', gap: 4 }}>
                  <button className="btn btn-danger btn-sm" onClick={handleDeleteImage}>Confirm</button>
                  <button className="btn btn-sm" onClick={() => setConfirmDelete(false)}>Cancel</button>
                </div>
              ) : (
                <button className="btn btn-sm" onClick={() => setConfirmDelete(true)} title="Delete current image">
                  <Trash2 size={13} />
                </button>
              )
            )}
          </div>
          {!activeImage ? (
            <div className="card-sub">No active image selected.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                <div className="seg-control">
                  {['unlabeled', 'labeled', 'reviewed'].map((st) => (
                    <button
                      key={st}
                      type="button"
                      className={`seg-btn ${imgStatus === st ? 'active' : ''}`}
                      style={{ height: 24, padding: '0 8px', fontSize: 11, textTransform: 'capitalize' }}
                      onClick={() => { setImgStatus(st); scheduleAutosave(boxes, st, true); }}
                    >
                      {st}
                    </button>
                  ))}
                </div>
                <div style={{ display: 'flex', gap: 4 }}>
                  <button className="btn btn-sm" onClick={() => handlePrelabel(false)} disabled={prelabeling}>
                    <Sparkles size={12} /> Pre-label
                  </button>
                  {boxes.length > 0 && (
                    <button
                      className="btn btn-sm"
                      title="Clear all boxes on frame (Undoable with Cmd+Z)"
                      onClick={() => { setSelectedBoxId(null); commitBoxes([]); }}
                    >
                      <Eraser size={12} />
                    </button>
                  )}
                </div>
              </div>

              {selectedBox ? (
                <div style={{ padding: 10, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--surface-muted)', display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                    <span className="mono tnum" style={{ fontWeight: 600, fontSize: 11.5 }}>
                      {Math.round(selectedBox.x2 - selectedBox.x1)}×{Math.round(selectedBox.y2 - selectedBox.y1)}px
                      {' · AR '}
                      {((selectedBox.y2 - selectedBox.y1) / Math.max(selectedBox.x2 - selectedBox.x1, 1)).toFixed(2)}
                    </span>
                    <div style={{ display: 'flex', gap: 4 }}>
                      <button className="btn btn-sm" onClick={duplicateSelectedBox} title="Duplicate Selected Box (Cmd/Ctrl+D)">
                        <Copy size={12} />
                      </button>
                      <button
                        className="btn btn-sm"
                        title="Remove Selected Box (Del)"
                        onClick={() => {
                          const next = boxes.filter((b) => b.id !== selectedBox.id);
                          setSelectedBoxId(next[0]?.id || null);
                          commitBoxes(next);
                        }}
                      >
                        <Eraser size={12} />
                      </button>
                    </div>
                  </div>
                  <label style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
                    Class Tag
                    <input
                      className="input"
                      style={{ marginTop: 4 }}
                      value={selectedBox.label || 'person'}
                      onChange={(e) => commitBoxes(boxes.map((b) => (b.id === selectedBox.id ? { ...b, label: e.target.value, source: 'human' } : b)))}
                    />
                  </label>
                  <label style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
                    Person Identity ID (for Re-ID Training)
                    <input
                      className="input mono"
                      list="known-person-ids"
                      placeholder="e.g. id_0141 or id_G0045"
                      style={{ marginTop: 4 }}
                      value={selectedBox.person_id || ''}
                      onChange={(e) => commitBoxes(boxes.map((b) => (b.id === selectedBox.id ? { ...b, person_id: e.target.value, source: 'human' } : b)))}
                    />
                    <datalist id="known-person-ids">
                      {(workspace?.known_ids || []).map((id) => <option key={id} value={id} />)}
                    </datalist>
                  </label>
                  {(workspace?.known_ids || []).length > 0 && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                      <input
                        className="input"
                        style={{ height: 26, fontSize: 11 }}
                        placeholder="Filter known IDs..."
                        value={idSearch}
                        onChange={(e) => setIdSearch(e.target.value)}
                      />
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, maxHeight: 84, overflowY: 'auto' }}>
                        {filteredKnownIds.slice(0, 18).map((pid, idx) => {
                          const sw = personColorStyle(pid);
                          const isCur = selectedBox.person_id === pid;
                          return (
                            <button
                              key={pid}
                              type="button"
                              className={`btn btn-sm mono ${isCur ? 'btn-primary' : ''}`}
                              style={{ height: 22, padding: '0 6px', fontSize: 10.5, gap: 4 }}
                              onClick={() => commitBoxes(boxes.map((b) => (b.id === selectedBox.id ? { ...b, person_id: pid, source: 'human' } : b)))}
                            >
                              <span style={{ width: 7, height: 7, borderRadius: '50%', background: sw.background, display: 'inline-block' }} />
                              {idx < 9 ? `${idx + 1}:` : ''}{pid}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="card-sub">Switch to Draw (N) or click a box to edit class and Person ID.</div>
              )}

              <div style={{ maxHeight: 280, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                {boxes.map((b, i) => {
                  const low = b.source === 'model' && (b.conf ?? 1) < lowConfThresh;
                  const sw = low ? '#f59e0b' : personColorStyle(b.person_id).background;
                  return (
                    <button
                      key={b.id}
                      type="button"
                      className={`studio-box-row ${b.id === selectedBoxId ? 'active' : ''}`}
                      onClick={() => setSelectedBoxId(b.id)}
                    >
                      <span className="mono" style={{ fontSize: 11.5, display: 'inline-flex', alignItems: 'center', gap: 6, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        <span style={{ width: 8, height: 8, borderRadius: '50%', background: sw, flexShrink: 0 }} />
                        #{i + 1} · {b.person_id || b.label || 'person'}
                      </span>
                      <span className="mono tnum" style={{ fontSize: 11, color: low ? 'var(--c-amber)' : 'var(--ink-muted)', flexShrink: 0 }}>
                        {b.source} · {((b.conf ?? 1) * 100).toFixed(0)}%
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Image Queue Strip Below Wide Canvas */}
      {!isFullscreen && (
        <div
          className="card studio-queue-card"
          onDragOver={(e) => { e.preventDefault(); setDropActive(true); }}
          onDragLeave={() => setDropActive(false)}
          onDrop={(e) => { e.preventDefault(); setDropActive(false); handleBulkFiles(e.dataTransfer.files); }}
        >
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h3 className="card-title">Annotation Image Queue</h3>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11.5, color: 'var(--ink-muted)' }}>
                Low Conf &lt; {Math.round(lowConfThresh * 100)}%
                <input
                  type="range"
                  min={0.35}
                  max={0.85}
                  step={0.05}
                  value={lowConfThresh}
                  onChange={(e) => setLowConfThresh(Number(e.target.value))}
                  style={{ width: 76 }}
                />
              </label>
              <select className="select" value={filterStatus} onChange={(e) => { setFilterStatus(e.target.value); setThumbPage(0); }}>
                <option value="all">All ({progress.total})</option>
                <option value="unlabeled">Unlabeled ({progress.unlabeled})</option>
                <option value="labeled">Labeled ({progress.labeled})</option>
                <option value="reviewed">Reviewed ({progress.reviewed})</option>
              </select>
              <select className="select" value={sortBy} onChange={(e) => { setSortBy(e.target.value); setThumbPage(0); }}>
                <option value="low_conf">Sort: Low Confidence First</option>
                <option value="unlabeled">Sort: Unlabeled First</option>
                <option value="name">Sort: Filename</option>
              </select>
              {visibleImages.length > 0 && (
                <button
                  className="btn btn-sm"
                  disabled={batchUpdating}
                  onClick={() => handleBatchStatus('reviewed')}
                  title="Mark all currently filtered images as reviewed"
                >
                  <CheckCheck size={13} /> Mark Filtered Reviewed
                </button>
              )}
            </div>
          </div>

          {visibleImages.length === 0 ? (
            <div className="empty-box" style={{ minHeight: 110 }}>
              <ImagePlus size={22} />
              <div>Drop JPG/PNG images here, upload in bulk, or import low-confidence run frames above.</div>
            </div>
          ) : (
            <div className="studio-thumb-grid">
              {pagedThumbs.map((im) => {
                const active = im.id === selectedId;
                const imW = Math.max(im.width || 1, 1);
                const imH = Math.max(im.height || 1, 1);
                return (
                  <button
                    key={im.id}
                    type="button"
                    className={`studio-thumb-item ${active ? 'active' : ''}`}
                    onClick={() => setSelectedId(im.id)}
                  >
                    <div className="studio-thumb-frame">
                      <img
                        src={`/api/annotate/image?id=${encodeURIComponent(im.id)}`}
                        alt={im.orig_name}
                        className="studio-thumb-img"
                      />
                      <svg className="studio-thumb-svg" viewBox={`0 0 ${imW} ${imH}`} preserveAspectRatio="xMidYMid slice">
                        {(im.boxes || []).map((b, bi) => {
                          const low = b.source === 'model' && (b.conf ?? 1) < lowConfThresh;
                          const col = low ? '#f59e0b' : personColorStyle(b.person_id).background;
                          return (
                            <rect
                              key={b.id || bi}
                              x={b.x1}
                              y={b.y1}
                              width={Math.max(2, b.x2 - b.x1)}
                              height={Math.max(2, b.y2 - b.y1)}
                              fill="none"
                              stroke={col}
                              strokeWidth={Math.max(4, imW / 90)}
                            />
                          );
                        })}
                      </svg>
                    </div>
                    <div style={{ minWidth: 0, flex: 1, textAlign: 'left' }}>
                      <div className="studio-thumb-name">{im.orig_name || im.filename}</div>
                      <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap', marginTop: 4 }}>
                        <span className={`badge ${statusBadge(im.status)}`} style={{ fontSize: 10, padding: '1px 6px' }}>
                          {im.status}
                        </span>
                        <span className="badge tnum" style={{ fontSize: 10, padding: '1px 6px' }}>
                          {(im.boxes || []).length}b
                        </span>
                        {im.min_conf != null && im.min_conf < 1.0 && (
                          <span className={`badge tnum ${im.min_conf < lowConfThresh ? 'badge-warn' : ''}`} style={{ fontSize: 10, padding: '1px 6px' }}>
                            {(im.min_conf * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <Pagination
            compact
            total={visibleImages.length}
            page={thumbPage}
            pageSize={thumbPageSize}
            pageSizes={[6, 12, 24]}
            onPageChange={setThumbPage}
            onPageSizeChange={setThumbPageSize}
            unit="imgs"
          />
        </div>
      )}

      {/* Export & Training Controls (Spacious 2-Column Row Below Canvas) */}
      {!isFullscreen && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Dataset Export</h3>
              <span className="badge tnum">{progress.labeled + progress.reviewed} ready images</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <p className="card-sub" style={{ margin: 0 }}>
                Export labeled and reviewed bounding boxes into Re-ID identity folders (`reid_annotated`) or YOLO detection labels (`yolo_annotated`).
              </p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button className="btn btn-sm" onClick={() => handleExport('reid')}>
                  <Plus size={12} /> Save Re-ID Crops
                </button>
                <button className="btn btn-sm" onClick={() => handleExport('yolo')}>
                  <Plus size={12} /> Save YOLO Labels
                </button>
                <button className="btn btn-sm" onClick={() => handleDownloadZip('reid')}>
                  <Download size={12} /> Re-ID ZIP
                </button>
                <button className="btn btn-sm" onClick={() => handleDownloadZip('yolo')}>
                  <Download size={12} /> YOLO ZIP
                </button>
              </div>
              {exportInfo && (
                <div className="card-sub mono">
                  Saved {exportInfo.format}: {exportInfo.crops ?? exportInfo.boxes} items in {exportInfo.path}
                </div>
              )}
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Benchmark Retraining</h3>
              <span className="badge badge-info tnum">{ds?.reid_train?.identities || 0} base IDs</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="studio-form-grid">
                <label style={{ fontSize: 11.5, color: 'var(--ink-secondary)' }}>
                  Epochs
                  <input className="input mono" type="number" min="1" max="40" value={trainEpochs} onChange={(e) => setTrainEpochs(e.target.value)} style={{ marginTop: 4 }} />
                </label>
                <label style={{ fontSize: 11.5, color: 'var(--ink-secondary)' }}>
                  Learning Rate
                  <input className="input mono" value={trainLr} onChange={(e) => setTrainLr(e.target.value)} style={{ marginTop: 4 }} />
                </label>
              </div>
              <button
                className="btn btn-primary"
                disabled={trainJob?.state === 'running'}
                onClick={handleRetrain}
              >
                {trainJob?.state === 'running' ? <RefreshCw size={13} className="spin" /> : <Play size={13} />}
                <span>
                  {trainJob?.state === 'running'
                    ? (trainJob.current_epoch > 0
                      ? `Epoch ${trainJob.current_epoch}/${trainJob.epochs}...`
                      : (trainJob.stage_message || 'Preparing...'))
                    : 'Start Retraining & Test Benchmark'}
                </span>
              </button>

              {trainJob?.state === 'running' && (
                <>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(100, Math.round((100 * (trainJob.current_epoch || 0)) / Math.max(trainJob.epochs || 1, 1)))}%`,
                        background: 'var(--c-emerald)',
                      }}
                    />
                  </div>
                  {trainJob.stage_message && (
                    <div className="card-sub mono" style={{ fontSize: 11 }}>{trainJob.stage_message}</div>
                  )}
                </>
              )}

              {(trainJob?.history?.length > 0 || ds?.training_history?.length > 0) && (() => {
                const rows = (trainJob?.history?.length ? trainJob.history : ds.training_history).slice(-12);
                const maxLoss = Math.max(...rows.map((r) => Number(r.loss) || 0), 0.1);
                return (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, padding: '8px 10px', border: '1px solid var(--border)', borderRadius: 8, background: 'var(--surface-muted)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--ink-secondary)' }}>
                      <span>Training Loss &amp; Val mAP ({rows.length} epochs)</span>
                      <span className="mono tnum">
                        loss {rows[rows.length - 1]?.loss ?? '—'} · val mAP {fmtPct(rows[rows.length - 1]?.val?.proto_mAP)}
                      </span>
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: `repeat(${rows.length}, minmax(0, 1fr))`, gap: 4, alignItems: 'end', height: 42 }}>
                      {rows.map((r) => {
                        const lh = Math.max(12, Math.round((Number(r.loss || 0) / maxLoss) * 100));
                        const vm = r.val?.proto_mAP != null ? Math.max(12, Math.round(Number(r.val.proto_mAP) * 100)) : null;
                        return (
                          <div key={r.epoch} title={`Epoch ${r.epoch}: loss=${r.loss}, val mAP=${fmtPct(r.val?.proto_mAP)}`} style={{ display: 'flex', alignItems: 'end', gap: 1, height: '100%' }}>
                            <div style={{ flex: 1, height: `${lh}%`, background: 'var(--ink-muted)', borderRadius: '2px 2px 0 0', opacity: 0.45 }} />
                            {vm != null && <div style={{ flex: 1, height: `${vm}%`, background: 'var(--c-emerald)', borderRadius: '2px 2px 0 0' }} />}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}

              {trainJob?.comparison && (
                <div style={{ border: '1px solid var(--border)', borderRadius: 8, padding: 10, background: 'var(--surface-muted)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                    <span style={{ fontWeight: 600, fontSize: 12 }}>Benchmark ({trainJob.comparison.split})</span>
                    <span className={`badge ${trainJob.comparison.promoted ? 'badge-good' : 'badge-warn'}`}>
                      {trainJob.comparison.promoted ? 'Promoted New Model' : 'Kept Old Model'}
                    </span>
                  </div>
                  <table className="table mono" style={{ fontSize: 11 }}>
                    <thead>
                      <tr><th>Metric</th><th>Old</th><th>New</th></tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>Proto R1 / mAP</td>
                        <td>{fmtPct(trainJob.comparison.old_metrics?.proto_rank1)} / {fmtPct(trainJob.comparison.old_metrics?.proto_mAP)}</td>
                        <td>{fmtPct(trainJob.comparison.new_metrics?.proto_rank1)} / {fmtPct(trainJob.comparison.new_metrics?.proto_mAP)}</td>
                      </tr>
                      <tr>
                        <td>Crop R1 / mAP</td>
                        <td>{fmtPct(trainJob.comparison.old_metrics?.crop_rank1)} / {fmtPct(trainJob.comparison.old_metrics?.crop_mAP)}</td>
                        <td>{fmtPct(trainJob.comparison.new_metrics?.crop_rank1)} / {fmtPct(trainJob.comparison.new_metrics?.crop_mAP)}</td>
                      </tr>
                      <tr>
                        <td style={{ fontWeight: 600 }}>Composite Score</td>
                        <td>{fmtPct(trainJob.comparison.old_score)}</td>
                        <td style={{ fontWeight: 600 }}>{fmtPct(trainJob.comparison.new_score)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Paginated Dataset Class Balance & Model Versions Footer */}
      {ds && !isFullscreen && (
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Class Balance (Training + Annotated IDs)</h3>
              <span className="card-sub tnum">{ds.reid_train?.identities || 0} IDs · {ds.reid_train?.images || 0} crops</span>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              {pagedClasses.map((c) => {
                const mx = Math.max(...allClasses.map((x) => x.count), 1);
                return (
                  <div key={c.label} style={{ display: 'grid', gridTemplateColumns: '88px 1fr 44px', gap: 8, alignItems: 'center', fontSize: 12 }}>
                    <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{c.label}</span>
                    <div className="progress-track"><div className="progress-fill" style={{ width: `${(c.count / mx) * 100}%`, background: personColorStyle(c.label).background }} /></div>
                    <span className="mono tnum" style={{ textAlign: 'right', color: 'var(--ink-secondary)' }}>{c.count}</span>
                  </div>
                );
              })}
            </div>
            <Pagination
              compact
              total={allClasses.length}
              page={classPage}
              pageSize={classPageSize}
              pageSizes={[8, 16, 40]}
              onPageChange={setClassPage}
              onPageSizeChange={setClassPageSize}
              unit="IDs"
            />
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Model Versions &amp; Training History</h3>
              <span className="card-sub">{allVersions.length} checkpoints logged</span>
            </div>
            <div className="table-wrap">
              <table className="table mono" style={{ fontSize: 11.5 }}>
                <thead>
                  <tr><th>Version</th><th>Created</th><th>Val / Test mAP</th><th>Status</th></tr>
                </thead>
                <tbody>
                  {pagedVersions.map((v) => (
                    <tr key={v.version}>
                      <td style={{ fontWeight: 600 }}>{v.version}</td>
                      <td>{v.created_at}</td>
                      <td>{v.val_metrics?.proto_mAP != null ? fmtPct(v.val_metrics.proto_mAP) : '—'} / {v.test_metrics?.proto_mAP != null ? fmtPct(v.test_metrics.proto_mAP) : '—'}</td>
                      <td>
                        <span className={`badge ${v.promoted ? 'badge-good' : 'badge-warn'}`}>
                          {v.promoted ? 'active' : 'rejected'}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <Pagination
              compact
              total={allVersions.length}
              page={verPage}
              pageSize={verPageSize}
              pageSizes={[5, 10, 20]}
              onPageChange={setVerPage}
              onPageSizeChange={setVerPageSize}
              unit="versions"
            />
          </div>
        </div>
      )}
    </div>
  );
}
