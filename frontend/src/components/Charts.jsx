import React, { useState } from 'react';

const CAMERA_PALETTE = [
  { stroke: '#2563eb', dash: '', label: 'Blue' },
  { stroke: '#059669', dash: '5 3', label: 'Emerald' },
  { stroke: '#d97706', dash: '2 2', label: 'Amber' },
  { stroke: '#7c3aed', dash: '8 3 2 3', label: 'Violet' },
];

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
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#f0f0f2" strokeWidth="1" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9.5" fill="#71717a" className="mono">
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
                fill="#e2e8f0"
                stroke={isHot ? '#475569' : '#94a3b8'}
                strokeWidth={isHot ? '1.1' : '0.6'}
                rx="2"
              />
              <rect
                x={x + 2.5}
                y={padT + ph - hS}
                width={Math.max(bw - 5, 2)}
                height={hS}
                fill="#059669"
                fillOpacity={isHot ? '1' : '0.86'}
                stroke={isHot ? '#064e3b' : 'none'}
                strokeWidth={isHot ? '1' : '0'}
                rx="2"
              />
            </g>
          );
        })}
        {thr != null && (
          <g>
            <line x1={xForVal(thr)} y1={padT} x2={xForVal(thr)} y2={padT + ph} stroke="#d97706" strokeWidth="1.5" strokeDasharray="4 3" />
            <rect x={xForVal(thr) + 3} y={padT - 1} width="54" height="14" rx="3" fill="#fffbeb" stroke="#fde68a" strokeWidth="0.8" />
            <text x={xForVal(thr) + 7} y={padT + 9} fontSize="9" fill="#92400e" fontWeight="600" className="mono">
              thr {thr}
            </text>
          </g>
        )}
        {mode === 'cross' && confThr != null && (
          <g>
            <line x1={xForVal(confThr)} y1={padT} x2={xForVal(confThr)} y2={padT + ph} stroke="#2563eb" strokeWidth="1.3" strokeDasharray="2 2" />
            <rect x={xForVal(confThr) + 3} y={padT + 15} width="60" height="14" rx="3" fill="#eff6ff" stroke="#bfdbfe" strokeWidth="0.8" />
            <text x={xForVal(confThr) + 7} y={padT + 25} fontSize="9" fill="#1e40af" fontWeight="600" className="mono">
              conf {confThr}
            </text>
          </g>
        )}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="#d4d4d8" strokeWidth="1" />
        {[-0.2, 0.0, 0.2, 0.4, 0.6, 0.8].map((tick) => (
          <text key={tick} x={xForVal(tick)} y={H - 8} textAnchor="middle" fontSize="9.5" fill="#71717a" className="mono">
            {tick.toFixed(1)}
          </text>
        ))}
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, fontSize: 11.5, color: '#52525b', marginTop: 8 }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 10, borderRadius: 2, background: '#059669', display: 'inline-block' }} />
          Same Identity ({same.reduce((a, b) => a + b, 0).toLocaleString()} pairs)
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 10, borderRadius: 2, background: '#e2e8f0', border: '1px solid #94a3b8', display: 'inline-block' }} />
          Different People ({diff.reduce((a, b) => a + b, 0).toLocaleString()} pairs)
        </span>
      </div>
    </div>
  );
}

export function ActivityLineChart({ data }) {
  const [tip, setTip] = useState(null);
  const [focusCam, setFocusCam] = useState(null);
  const [hoverX, setHoverX] = useState(null);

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

  const xAt = (i) => padL + (mins.length <= 1 ? pw / 2 : (i / (mins.length - 1)) * pw);
  const yAt = (v) => padT + ph - (v / maxY) * ph;
  const tickStep = Math.max(1, Math.floor(mins.length / 6));

  return (
    <div style={{ position: 'relative' }} onMouseLeave={() => { setTip(null); setHoverX(null); }}>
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
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#f0f0f2" strokeWidth="1" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9.5" fill="#71717a" className="mono">
                {Math.round(maxY * f)}
              </text>
            </g>
          );
        })}
        {hoverX != null && (
          <line x1={hoverX} y1={padT} x2={hoverX} y2={padT + ph} stroke="#e4e4e7" strokeWidth="1" strokeDasharray="3 3" />
        )}
        {cams.map((cam, ci) => {
          const st = CAMERA_PALETTE[ci % CAMERA_PALETTE.length];
          const vals = data.series[cam];
          const pts = vals.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
          const isMuted = focusCam && focusCam !== cam;
          const isFocused = focusCam === cam;
          return (
            <g key={cam} style={{ opacity: isMuted ? 0.2 : 1, transition: 'opacity 0.16s ease' }}>
              <polyline
                fill="none"
                stroke={st.stroke}
                strokeWidth={isFocused ? '2.7' : '2.1'}
                strokeLinecap="round"
                strokeLinejoin="round"
                points={pts}
              />
              {vals.map((v, i) => (
                <circle
                  key={i}
                  cx={xAt(i)}
                  cy={yAt(v)}
                  r={isFocused ? '3.5' : '2.8'}
                  fill="#ffffff"
                  stroke={st.stroke}
                  strokeWidth="1.8"
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => {
                    setHoverX(xAt(i));
                    setTip({
                      leftPct: (xAt(i) / W) * 100,
                      topPct: (yAt(v) / H) * 100,
                      text: `${cam} · ${mins[i]}m: ${v} active GIDs`,
                    });
                  }}
                />
              ))}
            </g>
          );
        })}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="#d4d4d8" strokeWidth="1" />
        {mins
          .map((m, idx) => ({ m, idx }))
          .filter(({ idx }) => idx % tickStep === 0 || idx === mins.length - 1)
          .map(({ m, idx }) => (
            <text key={idx} x={xAt(idx)} y={H - 8} textAnchor="middle" fontSize="9.5" fill="#71717a" className="mono">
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
                padding: '3px 8px',
                borderRadius: 999,
                fontSize: 11,
                border: `1px solid ${active ? st.stroke : 'var(--border)'}`,
                background: active ? 'var(--surface)' : 'var(--surface-subtle)',
                color: active ? 'var(--ink)' : '#52525b',
                fontWeight: active ? 600 : 400,
                cursor: 'pointer',
              }}
              title="Click to isolate camera curve"
            >
              <span style={{ width: 8, height: 8, borderRadius: 99, background: st.stroke, display: 'inline-block' }} />
              {cam}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function SimpleBarHistogram({ labels, values, color = '#2563eb', unit = 'tracklets' }) {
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
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#f0f0f2" strokeWidth="1" />
              <text x={padL - 5} y={y + 3} textAnchor="end" fontSize="9" fill="#71717a" className="mono">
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
              style={{ cursor: 'pointer', opacity: dim ? 0.58 : 1, transition: 'opacity 0.14s ease' }}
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
                stroke={isHot ? '#09090b' : 'none'}
                strokeWidth={isHot ? '1.1' : '0'}
                rx="3.5"
              />
              {idx % 2 === 0 && (
                <text x={x + bw / 2} y={H - 8} textAnchor="middle" fontSize="9" fill="#71717a" className="mono">
                  {labels[idx].split('-')[0]}
                </text>
              )}
            </g>
          );
        })}
        <line x1={padL} y1={padT + ph} x2={W - padR} y2={padT + ph} stroke="#d4d4d8" strokeWidth="1" />
      </svg>
    </div>
  );
}
