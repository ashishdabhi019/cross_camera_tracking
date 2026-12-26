import React, { useState } from 'react';

export function Skel({ width = '100%', height = 14, radius = 6, style = {} }) {
  return (
    <div
      className="skeleton-block"
      style={{ width, height, borderRadius: radius, ...style }}
      aria-hidden="true"
    />
  );
}

export function KpiSkeletonGrid({ count = 5 }) {
  return (
    <div className="kpi-grid">
      {Array.from({ length: count }).map((_, i) => (
        <div key={i} className="kpi-card">
          <Skel width="58%" height={11} />
          <Skel width="44%" height={28} style={{ marginTop: 10 }} />
          <Skel width="78%" height={11} style={{ marginTop: 8 }} />
        </div>
      ))}
    </div>
  );
}

export function OverviewSkeleton() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <KpiSkeletonGrid count={5} />
      <div className="card">
        <Skel width="260px" height={14} />
        <Skel width="100%" height={10} radius={999} style={{ marginTop: 16, marginBottom: 14 }} />
        <div style={{ display: 'flex', gap: 10 }}>
          {Array.from({ length: 5 }).map((_, i) => <Skel key={i} width={96} height={30} radius={8} />)}
        </div>
      </div>
      <div className="card">
        <Skel width="210px" height={14} style={{ marginBottom: 14 }} />
        <div className="grid-2">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} style={{ display: 'grid', gridTemplateColumns: '140px 1fr', gap: 12, padding: 12, border: '1px solid var(--border)', borderRadius: 8 }}>
              <Skel width="140px" height={84} radius={6} />
              <div>
                <Skel width="65%" height={14} />
                <Skel width="85%" height={11} style={{ marginTop: 8 }} />
                <div style={{ display: 'flex', gap: 6, marginTop: 12 }}>
                  <Skel width={56} height={20} radius={999} />
                  <Skel width={56} height={20} radius={999} />
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export function AnalyticsSkeleton() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-2">
        {Array.from({ length: 2 }).map((_, i) => (
          <div key={i} className="card">
            <Skel width="55%" height={14} style={{ marginBottom: 16 }} />
            <Skel width="100%" height={200} radius={8} />
          </div>
        ))}
      </div>
      <div className="grid-3">
        {Array.from({ length: 3 }).map((_, i) => (
          <div key={i} className="card">
            <Skel width="65%" height={14} style={{ marginBottom: 12 }} />
            <Skel width="100%" height={145} radius={8} />
          </div>
        ))}
      </div>
      <div className="card">
        <Skel width="42%" height={14} style={{ marginBottom: 16 }} />
        {Array.from({ length: 4 }).map((_, i) => <Skel key={i} width="100%" height={34} style={{ marginBottom: 8 }} />)}
      </div>
    </div>
  );
}

export function TableSkeleton({ rows = 7 }) {
  return (
    <div className="card">
      <Skel width="38%" height={14} style={{ marginBottom: 16 }} />
      {Array.from({ length: rows }).map((_, i) => (
        <Skel key={i} width="100%" height={36} style={{ marginBottom: 8 }} />
      ))}
    </div>
  );
}

export function SplitSkeleton() {
  return (
    <div className="split-layout">
      <TableSkeleton rows={10} />
      <div className="card">
        <Skel width="48%" height={22} />
        <Skel width="72%" height={12} style={{ marginTop: 8, marginBottom: 18 }} />
        <div style={{ display: 'flex', gap: 8, marginBottom: 18 }}>
          {Array.from({ length: 5 }).map((_, i) => <Skel key={i} width={92} height={144} radius={8} />)}
        </div>
        <Skel width="100%" height={180} radius={8} />
      </div>
    </div>
  );
}

export function GridCardsSkeleton({ cols = 2, cards = 4, height = 250 }) {
  return (
    <div className={cols === 2 ? 'grid-2' : undefined} style={cols > 2 ? { display: 'grid', gridTemplateColumns: `repeat(auto-fill, minmax(175px, 1fr))`, gap: 12 } : undefined}>
      {Array.from({ length: cards }).map((_, i) => (
        <div key={i} className="card" style={{ padding: 12 }}>
          <Skel width="55%" height={13} style={{ marginBottom: 10 }} />
          <Skel width="100%" height={height} radius={8} />
        </div>
      ))}
    </div>
  );
}

export function ImageWithSkeleton({ src, alt, style = {}, className = '', loading = 'lazy' }) {
  const [loaded, setLoaded] = useState(false);

  return (
    <div style={{ position: 'relative', width: '100%', height: style.height || '100%', overflow: 'hidden', borderRadius: style.borderRadius || 0, background: 'var(--stage-bg)' }}>
      {!loaded && (
        <div className="skeleton-block" style={{ position: 'absolute', inset: 0, borderRadius: style.borderRadius || 0 }} />
      )}
      <img
        src={src}
        alt={alt}
        className={className}
        loading={loading}
        onLoad={() => setLoaded(true)}
        onError={() => setLoaded(true)}
        style={{
          ...style,
          opacity: loaded ? 1 : 0,
          transition: 'opacity 0.22s ease',
        }}
      />
    </div>
  );
}
