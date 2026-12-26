import React, { useMemo, useState } from 'react';

const CAMERA_PALETTE = [
  { stroke: '#10b981', fill: 'rgba(16, 185, 129, 0.14)', label: 'Emerald' },
  { stroke: '#8b5cf6', fill: 'rgba(139, 92, 246, 0.14)', label: 'Violet' },
  { stroke: '#f59e0b', fill: 'rgba(245, 158, 11, 0.14)', label: 'Amber' },
  { stroke: '#f43f5e', fill: 'rgba(244, 63, 94, 0.14)', label: 'Rose' },
  { stroke: '#0d9488', fill: 'rgba(13, 148, 136, 0.14)', label: 'Teal' },
  { stroke: '#f97316', fill: 'rgba(249, 115, 22, 0.14)', label: 'Coral' },
];

const TIER_COLORS = {
  confirmed: { color: '#10b981', label: 'Confirmed' },
  probable: { color: '#0d9488', label: 'Probable' },
  uncertain: { color: '#f59e0b', label: 'Uncertain' },
  rejected: { color: '#f43f5e', label: 'Rejected' },
  single: { color: '#8b5cf6', label: 'Single' },
  orphan: { color: '#71717a', label: 'Orphan' },
};

function smoothSplinePath(pts, baselineY) {
  if (!pts.length) return { line: '', area: '' };
  if (pts.length === 1) {
    const p = pts[0];
    return {
      line: `M ${p.x.toFixed(1)} ${p.y.toFixed(1)}`,
      area: `M ${p.x.toFixed(1)} ${baselineY.toFixed(1)} L ${p.x.toFixed(1)} ${p.y.toFixed(1)} L ${p.x.toFixed(1)} ${baselineY.toFixed(1)} Z`,
    };
  }
  let line = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i += 1) {
    const p0 = pts[i - 1] || pts[i];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[i + 2] || p2;
    const minY = Math.min(p1.y, p2.y);
    const maxY = Math.max(p1.y, p2.y);
    const c1x = p1.x + (p2.x - p0.x) / 6;
    const c1y = Math.max(minY, Math.min(maxY, p1.y + (p2.y - p0.y) / 6));
    const c2x = p2.x - (p3.x - p1.x) / 6;
    const c2y = Math.max(minY, Math.min(maxY, p2.y - (p3.y - p1.y) / 6));
    line += ` C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  }
  const first = pts[0];
  const last = pts[pts.length - 1];
  const area = `${line} L ${last.x.toFixed(1)} ${baselineY.toFixed(1)} L ${first.x.toFixed(1)} ${baselineY.toFixed(1)} Z`;
  return { line, area };
}

function polarPoint(cx, cy, r, deg) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function donutArcPath(cx, cy, r, startDeg, endDeg) {
  const span = Math.max(0.5, endDeg - startDeg);
  const s = polarPoint(cx, cy, r, startDeg);
  const e = polarPoint(cx, cy, r, endDeg);
  const large = span > 180 ? 1 : 0;
  return `M ${s.x.toFixed(2)} ${s.y.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${e.x.toFixed(2)} ${e.y.toFixed(2)}`;
}

export function ConfidenceDonutChart({ tiers, onSelectTier }) {
  const [hoverKey, setHoverKey] = useState(null);

  const segments = useMemo(() => {
    const keys = Object.keys(TIER_COLORS);
    const activeEntries = keys
      .map((k) => ({ key: k, count: tiers?.[k] || 0, ...TIER_COLORS[k] }))
      .filter((x) => x.count > 0);
    const total = Math.max(activeEntries.reduce((s, x) => s + x.count, 0), 1);
    const gapDeg = activeEntries.length > 1 ? 2.6 : 0;
    const availDeg = 360 - gapDeg * activeEntries.length;
    const minDeg = 5;
    const rawDegs = activeEntries.map((x) => Math.max((x.count / total) * availDeg, minDeg));
    const scale = availDeg / Math.max(rawDegs.reduce((a, b) => a + b, 0), 1);

    let cursor = gapDeg / 2;
    return activeEntries.map((x, idx) => {
      const span = rawDegs[idx] * scale;
      const startDeg = cursor;
      const endDeg = cursor + span;
      cursor = endDeg + gapDeg;
      return {
        ...x,
        pct: (x.count / total) * 100,
        path: donutArcPath(106, 106, 72, startDeg, endDeg),
        delay: idx * 75,
      };
    });
  }, [tiers]);

  const totalCount = segments.reduce((s, x) => s + x.count, 0);
  const active = segments.find((s) => s.key === hoverKey) || null;

  return (
    <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 24 }}>
      <div style={{ position: 'relative', width: 224, height: 224, margin: '0 auto', flexShrink: 0 }}>
        <svg viewBox="0 0 212 212" style={{ width: '100%', height: '100%', display: 'block' }}>
          <circle cx="106" cy="106" r="72" fill="none" stroke="var(--surface-subtle)" strokeWidth="30" />
          {segments.map((seg) => {
            const isHot = hoverKey === seg.key;
            return (
              <path
                key={seg.key}
                d={seg.path}
                fill="none"
                stroke={seg.color}
                strokeWidth={isHot ? '35' : '30'}
                strokeLinecap="butt"
                pathLength="100"
                className="chart-line-anim"
                style={{
                  '--delay': `${seg.delay}ms`,
                  cursor: 'pointer',
                  opacity: hoverKey && !isHot ? 0.36 : 1,
                  filter: isHot ? `drop-shadow(0 0 8px ${seg.color}55)` : 'none',
                  transition: 'stroke-width 0.16s ease, opacity 0.16s ease, filter 0.16s ease',
                }}
                onMouseEnter={() => setHoverKey(seg.key)}
                onMouseLeave={() => setHoverKey(null)}
                onClick={() => onSelectTier?.(seg.key)}
              />
            );
          })}
        </svg>
        <div
          style={{
            position: 'absolute',
            inset: 0,
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            pointerEvents: 'none',
            textAlign: 'center',
            padding: '0 26px',
          }}
        >
          <span className="tnum" style={{ fontSize: 27, fontWeight: 700, letterSpacing: '-0.025em', color: active ? active.color : 'var(--ink)' }}>
            {(active ? active.count : totalCount).toLocaleString()}
          </span>
          <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--ink-muted)', textTransform: 'uppercase', letterSpacing: '0.06em', marginTop: 3 }}>
            {active ? `${active.label} · ${active.pct.toFixed(1)}%` : 'Tracklets'}
          </span>
        </div>
      </div>

      <div style={{ flex: 1, minWidth: 200, display: 'flex', flexDirection: 'column', gap: 8 }}>
        {segments.map((seg) => {
          const isHot = hoverKey === seg.key;
          return (
            <button
              key={seg.key}
              type="button"
              onMouseEnter={() => setHoverKey(seg.key)}
              onMouseLeave={() => setHoverKey(null)}
              onClick={() => onSelectTier?.(seg.key)}
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: 5,
                width: '100%',
                padding: '7px 10px',
                borderRadius: 9,
                border: `1px solid ${isHot ? seg.color : 'var(--border)'}`,
                background: isHot ? 'var(--surface-subtle)' : 'var(--surface-muted)',
                color: 'var(--ink)',
                cursor: 'pointer',
                fontFamily: 'inherit',
                textAlign: 'left',
                transition: 'border-color 0.14s ease, background-color 0.14s ease',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, fontSize: 12 }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 500 }}>
                  <span style={{ width: 8, height: 8, borderRadius: 99, background: seg.color, flexShrink: 0 }} />
                  <span>{seg.label}</span>
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'baseline', gap: 8 }}>
                  <span className="mono tnum" style={{ fontSize: 10.5, color: 'var(--ink-muted)' }}>
                    {seg.pct.toFixed(1)}%
                  </span>
                  <span className="mono tnum" style={{ fontWeight: 600, color: 'var(--ink)' }}>
                    {seg.count}
                  </span>
                </span>
              </div>
              <div style={{ width: '100%', height: 3.5, borderRadius: 99, background: 'var(--surface-subtle)', overflow: 'hidden' }}>
                <div
                  style={{
                    width: `${Math.max(seg.pct, 1.5)}%`,
                    height: '100%',
                    borderRadius: 99,
                    background: seg.color,
                    transition: 'width 0.45s var(--ease-spring)',
                  }}
                />
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function CameraBreakdownChart({ cameras, onSelectCamera }) {
  const [tip, setTip] = useState(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  if (!cameras || cameras.length === 0) {
    return <div className="card-sub">No camera statistics available.</div>;
  }

  const maxVal = Math.max(...cameras.map((c) => Math.max(c.unique_global_ids || 0, c.unique_local_ids || 0)), 1);
  const W = 540;
  const H = 228;
  const padL = 38;
  const padR = 14;
  const padT = 18;
  const padB = 34;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const groupW = pw / cameras.length;
  const barW = Math.min(24, groupW * 0.28);

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => { setTip(null); setHoverIdx(null); }}>
      {tip && (
        <div className="chart-tooltip mono" style={{ left: `${tip.leftPct}%`, top: `${tip.topPct}%` }}>
          {tip.text}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.5, 1].map((f) => {
          const y = padT + ph * (1 - f);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="var(--ink-muted)" className="mono">
                {Math.round(maxVal * f)}
              </text>
            </g>
          );
        })}
        {cameras.map((c, idx) => {
          const st = CAMERA_PALETTE[idx % CAMERA_PALETTE.length];
          const cx = padL + idx * groupW + groupW / 2;
          const gidsH = ((c.unique_global_ids || 0) / maxVal) * ph;
          const localH = ((c.unique_local_ids || 0) / maxVal) * ph;
          const isHot = hoverIdx === idx;
          const shortName = c.camera.replace('bullpen_camera_', 'Bullpen C').replace('entrance_camera_', 'Entrance C');
          return (
            <g
              key={c.camera}
              style={{ cursor: 'pointer', opacity: hoverIdx !== null && !isHot ? 0.52 : 1, transition: 'opacity 0.14s ease' }}
              onClick={() => onSelectCamera?.(c.camera)}
              onMouseEnter={() => {
                setHoverIdx(idx);
                setTip({
                  leftPct: (cx / W) * 100,
                  topPct: (Math.max(padT + ph - Math.max(gidsH, localH), padT + 14) / H) * 100,
                  text: `${c.camera}: ${c.unique_global_ids} GIDs · ${c.unique_local_ids} local · ${(c.detections || 0).toLocaleString()} dets`,
                });
              }}
            >
              <rect x={padL + idx * groupW} y={padT} width={groupW} height={ph} fill="transparent" />
              <rect
                x={cx - barW - 2}
                y={padT + ph - gidsH}
                width={barW}
                height={gidsH}
                rx="4"
                fill={st.stroke}
                className="chart-bar-anim"
                style={{ '--delay': `${idx * 75}ms` }}
              />
              <rect
                x={cx + 2}
                y={padT + ph - localH}
                width={barW}
                height={localH}
                rx="4"
                fill={st.stroke}
                fillOpacity="0.34"
                stroke={st.stroke}
                strokeWidth="1"
                className="chart-bar-anim"
                style={{ '--delay': `${idx * 75 + 45}ms` }}
              />
              <text x={cx} y={H - 10} textAnchor="middle" fontSize="10" fill="var(--ink-secondary)" fontWeight="500">
                {shortName}
              </text>
            </g>
          );
        })}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="var(--chart-axis)" strokeWidth="1" />
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, fontSize: 11, color: 'var(--ink-secondary)', marginTop: 4 }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 9, height: 9, borderRadius: 2, background: '#10b981', display: 'inline-block' }} />
          Solid: Unique Global IDs
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 9, height: 9, borderRadius: 2, background: 'rgba(139, 92, 246, 0.35)', border: '1px solid #8b5cf6', display: 'inline-block' }} />
          Tinted: Local Track IDs
        </span>
      </div>
    </div>
  );
}

export function SimilarityHistogramChart({ hist, mode = 'cross' }) {
  const [tip, setTip] = useState(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  if (!hist || !hist.bins || hist.bins.length === 0) {
    return <div className="card-sub">No pairwise similarity data in this run.</div>;
  }

  const bins = hist.bins;
  const same = mode === 'cross' ? hist.same_cross : hist.same_intra;
  const diff = mode === 'cross' ? hist.diff_cross : hist.diff_intra;
  const sumS = Math.max(same.reduce((a, b) => a + b, 0), 1);
  const sumD = Math.max(diff.reduce((a, b) => a + b, 0), 1);
  const pSame = same.map((v) => v / sumS);
  const pDiff = diff.map((v) => v / sumD);
  const maxY = Math.max(...pSame, ...pDiff, 0.05);

  const W = 560;
  const H = 220;
  const padL = 38;
  const padR = 14;
  const padT = 22;
  const padB = 30;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const bw = pw / bins.length;

  const thr = mode === 'cross' ? hist.thresholds?.cross_cam : hist.thresholds?.same_cam;
  const confThr = hist.thresholds?.confirmed;
  const xForVal = (val) => padL + ((val - -0.3) / 1.3) * pw;

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => { setTip(null); setHoverIdx(null); }}>
      {tip && (
        <div className="chart-tooltip mono" style={{ left: `${tip.leftPct}%`, top: `${tip.topPct}%` }}>
          {tip.text}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.5, 1].map((f) => {
          const y = padT + ph * (1 - f);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="var(--ink-muted)" className="mono">
                {Math.round(maxY * f * 100)}%
              </text>
            </g>
          );
        })}
        {bins.map((b, idx) => {
          const x = padL + idx * bw;
          const hD = (pDiff[idx] / maxY) * ph;
          const hS = (pSame[idx] / maxY) * ph;
          const isHot = hoverIdx === idx;
          const dim = hoverIdx !== null && !isHot;
          const leftPct = ((x + bw / 2) / W) * 100;
          const topPct = (Math.min(padT + ph - Math.max(hD, hS), padT + ph - 20) / H) * 100;
          return (
            <g
              key={b}
              style={{ cursor: 'crosshair', opacity: dim ? 0.52 : 1, transition: 'opacity 0.14s ease' }}
              onMouseEnter={() => {
                setHoverIdx(idx);
                setTip({
                  leftPct,
                  topPct,
                  text: `cos=${b.toFixed(2)} | Same ${same[idx]} (${(pSame[idx] * 100).toFixed(1)}%) · Diff ${diff[idx]} (${(pDiff[idx] * 100).toFixed(1)}%)`,
                });
              }}
            >
              <rect x={x} y={padT} width={bw} height={ph} fill="transparent" />
              <rect
                x={x + 1}
                y={padT + ph - hD}
                width={Math.max(bw - 2, 2)}
                height={hD}
                fill="#8b5cf6"
                fillOpacity={isHot ? '0.45' : '0.26'}
                stroke="#8b5cf6"
                strokeOpacity={isHot ? '0.9' : '0.5'}
                strokeWidth="0.8"
                rx="2.5"
                className="chart-bar-anim"
                style={{ '--delay': `${idx * 16}ms` }}
              />
              <rect
                x={x + 2.5}
                y={padT + ph - hS}
                width={Math.max(bw - 5, 2)}
                height={hS}
                fill="#10b981"
                fillOpacity={isHot ? '1' : '0.88'}
                stroke={isHot ? 'var(--ink)' : 'none'}
                strokeWidth={isHot ? '1' : '0'}
                rx="2.5"
                className="chart-bar-anim"
                style={{ '--delay': `${idx * 16 + 40}ms` }}
              />
            </g>
          );
        })}
        {thr != null && (
          <g>
            <line x1={xForVal(thr)} y1={padT} x2={xForVal(thr)} y2={padT + ph} stroke="#f59e0b" strokeWidth="1.6" strokeDasharray="4 3" />
            <rect x={xForVal(thr) + 3} y={padT - 1} width="54" height="14" rx="3" fill="var(--surface)" stroke="#f59e0b" strokeWidth="0.9" />
            <text x={xForVal(thr) + 7} y={padT + 9} fontSize="9" fill="#f59e0b" fontWeight="600" className="mono">
              thr {thr}
            </text>
          </g>
        )}
        {mode === 'cross' && confThr != null && (
          <g>
            <line x1={xForVal(confThr)} y1={padT} x2={xForVal(confThr)} y2={padT + ph} stroke="#0d9488" strokeWidth="1.5" strokeDasharray="2 2" />
            <rect x={xForVal(confThr) + 3} y={padT + 15} width="60" height="14" rx="3" fill="var(--surface)" stroke="#0d9488" strokeWidth="0.9" />
            <text x={xForVal(confThr) + 7} y={padT + 25} fontSize="9" fill="#0d9488" fontWeight="600" className="mono">
              conf {confThr}
            </text>
          </g>
        )}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="var(--chart-axis)" strokeWidth="1" />
        {[-0.2, 0.0, 0.2, 0.4, 0.6, 0.8].map((tick) => (
          <text key={tick} x={xForVal(tick)} y={H - 8} textAnchor="middle" fontSize="9.5" fill="var(--ink-muted)" className="mono">
            {tick.toFixed(1)}
          </text>
        ))}
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, fontSize: 11.5, color: 'var(--ink-secondary)', marginTop: 8 }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 10, borderRadius: 2.5, background: '#10b981', display: 'inline-block' }} />
          Same Identity ({same.reduce((a, b) => a + b, 0).toLocaleString()} pairs)
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 10, borderRadius: 2.5, background: 'rgba(139, 92, 246, 0.34)', border: '1px solid #8b5cf6', display: 'inline-block' }} />
          Different People ({diff.reduce((a, b) => a + b, 0).toLocaleString()} pairs)
        </span>
      </div>
    </div>
  );
}

export function ActivityLineChart({ data }) {
  const [tip, setTip] = useState(null);
  const [focusCam, setFocusCam] = useState(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  if (!data || !data.minutes || data.minutes.length === 0) {
    return <div className="card-sub">No activity timeline available.</div>;
  }
  const mins = data.minutes;
  const cams = Object.keys(data.series || {});
  const allVals = cams.flatMap((c) => data.series[c]);
  const maxY = Math.max(...allVals, 1);

  const W = 560;
  const H = 220;
  const padL = 34;
  const padR = 14;
  const padT = 22;
  const padB = 30;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const baselineY = padT + ph;

  const xAt = (i) => padL + (mins.length <= 1 ? pw / 2 : (i / (mins.length - 1)) * pw);
  const yAt = (v) => padT + ph - (v / maxY) * ph;
  const tickStep = Math.max(1, Math.floor(mins.length / 6));

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => { setTip(null); setHoverIdx(null); }}>
      {tip && (
        <div className="chart-tooltip mono" style={{ left: `${tip.leftPct}%`, top: `${tip.topPct}%` }}>
          {tip.text}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.5, 1].map((f) => {
          const y = padT + ph * (1 - f);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9.5" fill="var(--ink-muted)" className="mono">
                {Math.round(maxY * f)}
              </text>
            </g>
          );
        })}
        {hoverIdx != null && (
          <line x1={xAt(hoverIdx)} y1={padT} x2={xAt(hoverIdx)} y2={baselineY} stroke="var(--chart-axis)" strokeWidth="1.2" strokeDasharray="3 3" />
        )}
        {cams.map((cam, ci) => {
          const st = CAMERA_PALETTE[ci % CAMERA_PALETTE.length];
          const vals = data.series[cam];
          const pts = vals.map((v, i) => ({ x: xAt(i), y: yAt(v), v }));
          const { line, area } = smoothSplinePath(pts, baselineY);
          const isMuted = focusCam && focusCam !== cam;
          const isFocused = focusCam === cam;
          return (
            <g key={cam} style={{ opacity: isMuted ? 0.16 : 1, transition: 'opacity 0.18s ease' }}>
              <path
                d={area}
                fill={st.fill}
                className="chart-area-anim"
                style={{ '--delay': `${ci * 90 + 180}ms`, pointerEvents: 'none' }}
              />
              <path
                d={line}
                fill="none"
                stroke={st.stroke}
                strokeWidth={isFocused ? '2.8' : '2.2'}
                strokeLinecap="round"
                strokeLinejoin="round"
                pathLength="100"
                className="chart-line-anim"
                style={{ '--delay': `${ci * 90}ms` }}
              />
              {pts.map((p, i) => (
                <circle
                  key={i}
                  cx={p.x}
                  cy={p.y}
                  r={hoverIdx === i ? '4.4' : isFocused ? '3.3' : '2.5'}
                  fill={hoverIdx === i ? st.stroke : 'var(--surface)'}
                  stroke={st.stroke}
                  strokeWidth="1.9"
                  className="chart-dot-anim"
                  style={{ '--delay': `${ci * 70 + Math.min(i * 18, 420)}ms`, cursor: 'pointer', transition: 'r 0.12s ease' }}
                  onMouseEnter={() => {
                    setHoverIdx(i);
                    setTip({
                      leftPct: (p.x / W) * 100,
                      topPct: (p.y / H) * 100,
                      text: `${cam} · ${mins[i]}m: ${p.v} active GIDs`,
                    });
                  }}
                />
              ))}
            </g>
          );
        })}
        <line x1={padL} y1={baselineY} x2={W - padR} y2={baselineY} stroke="var(--chart-axis)" strokeWidth="1" />
        {mins
          .map((m, idx) => ({ m, idx }))
          .filter(({ idx }) => idx % tickStep === 0 || idx === mins.length - 1)
          .map(({ m, idx }) => (
            <text key={idx} x={xAt(idx)} y={H - 8} textAnchor="middle" fontSize="9.5" fill="var(--ink-muted)" className="mono">
              {m}m
            </text>
          ))}
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 8 }}>
        {cams.map((cam, ci) => {
          const st = CAMERA_PALETTE[ci % CAMERA_PALETTE.length];
          const active = focusCam === cam;
          return (
            <button
              key={cam}
              type="button"
              onClick={() => setFocusCam((c) => (c === cam ? null : cam))}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                padding: '4px 9px',
                borderRadius: 999,
                fontSize: 11,
                border: `1px solid ${active ? st.stroke : 'var(--border)'}`,
                background: active ? 'var(--surface)' : 'var(--surface-subtle)',
                color: active ? 'var(--ink)' : 'var(--ink-secondary)',
                fontWeight: active ? 600 : 500,
                cursor: 'pointer',
              }}
              title="Click to isolate camera curve"
            >
              <span style={{ width: 9, height: 9, borderRadius: 99, background: st.stroke, display: 'inline-block' }} />
              {cam}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function SimpleBarHistogram({ labels, values, color = 'var(--c-teal)', unit = 'tracklets' }) {
  const [tip, setTip] = useState(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  if (!labels || !values || labels.length === 0) return null;
  const maxY = Math.max(...values, 1);
  const W = 420;
  const H = 165;
  const padL = 34;
  const padR = 10;
  const padT = 14;
  const padB = 26;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const bw = pw / labels.length;

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => { setTip(null); setHoverIdx(null); }}>
      {tip && (
        <div className="chart-tooltip mono" style={{ left: `${tip.leftPct}%`, top: `${tip.topPct}%` }}>
          {tip.text}
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.5, 1].map((f) => {
          const y = padT + ph * (1 - f);
          return (
            <g key={f}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9" fill="var(--ink-muted)" className="mono">
                {Math.round(maxY * f)}
              </text>
            </g>
          );
        })}
        {values.map((v, idx) => {
          const h = (v / maxY) * ph;
          const x = padL + idx * bw;
          const isHot = hoverIdx === idx;
          const dim = hoverIdx !== null && !isHot;
          return (
            <g
              key={labels[idx]}
              style={{ cursor: 'pointer', opacity: dim ? 0.52 : 1, transition: 'opacity 0.14s ease' }}
              onMouseEnter={() => {
                setHoverIdx(idx);
                setTip({
                  leftPct: ((x + bw / 2) / W) * 100,
                  topPct: (Math.max(padT + ph - h, padT + 14) / H) * 100,
                  text: `${labels[idx]}: ${v} ${unit}`,
                });
              }}
            >
              <rect x={x} y={padT} width={bw} height={ph} fill="transparent" />
              <rect
                x={x + 3.5}
                y={padT + ph - h}
                width={Math.max(bw - 7, 4)}
                height={h}
                fill={color}
                fillOpacity={isHot ? '1' : '0.86'}
                stroke={isHot ? 'var(--ink)' : 'none'}
                strokeWidth={isHot ? '1.1' : '0'}
                rx="4"
                className="chart-bar-anim"
                style={{ '--delay': `${idx * 35}ms` }}
              />
              {idx % 2 === 0 && (
                <text x={x + bw / 2} y={H - 8} textAnchor="middle" fontSize="9" fill="var(--ink-muted)" className="mono">
                  {labels[idx].split('-')[0]}
                </text>
              )}
            </g>
          );
        })}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="var(--chart-axis)" strokeWidth="1" />
      </svg>
    </div>
  );
}
