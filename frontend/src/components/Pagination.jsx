import React from 'react';
import { ChevronLeft, ChevronRight, ChevronsLeft, ChevronsRight } from 'lucide-react';

function buildPageRange(page, totalPages) {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, i) => i);
  }
  const pages = [0];
  const left = Math.max(1, page - 1);
  const right = Math.min(totalPages - 2, page + 1);
  if (left > 1) pages.push('ellipsis-left');
  for (let i = left; i <= right; i += 1) pages.push(i);
  if (right < totalPages - 2) pages.push('ellipsis-right');
  pages.push(totalPages - 1);
  return pages;
}

export function Pagination({
  total = 0,
  page = 0,
  pageSize = 25,
  pageSizes = [12, 25, 50, 100],
  onPageChange,
  onPageSizeChange,
  unit = 'items',
  compact = false,
}) {
  const safeSize = Math.max(1, Number(pageSize) || 25);
  const totalPages = Math.max(1, Math.ceil(total / safeSize));
  const safePage = Math.max(0, Math.min(page, totalPages - 1));
  const start = total === 0 ? 0 : safePage * safeSize + 1;
  const end = Math.min(total, (safePage + 1) * safeSize);
  const tokens = buildPageRange(safePage, totalPages);

  if (total === 0 && !onPageSizeChange) return null;

  return (
    <div className={`pagination-bar ${compact ? 'compact' : ''}`}>
      <div className="pagination-meta">
        <span className="tnum">
          Showing <b>{start}</b>–<b>{end}</b> of <b>{total.toLocaleString()}</b> {unit}
        </span>
        {onPageSizeChange && pageSizes.length > 0 && (
          <label className="pagination-size">
            <span>Rows</span>
            <select
              className="select pagination-select"
              value={safeSize}
              onChange={(e) => {
                onPageSizeChange(Number(e.target.value));
                if (onPageChange) onPageChange(0);
              }}
            >
              {pageSizes.map((sz) => (
                <option key={sz} value={sz}>{sz}</option>
              ))}
            </select>
          </label>
        )}
      </div>

      {totalPages > 1 && (
        <div className="pagination-controls" role="navigation" aria-label="Pagination">
          {!compact && (
            <button
              type="button"
              className="page-btn"
              disabled={safePage === 0}
              onClick={() => onPageChange(0)}
              title="First page"
              aria-label="First page"
            >
              <ChevronsLeft size={14} />
            </button>
          )}
          <button
            type="button"
            className="page-btn"
            disabled={safePage === 0}
            onClick={() => onPageChange(Math.max(0, safePage - 1))}
            title="Previous page"
            aria-label="Previous page"
          >
            <ChevronLeft size={14} />
          </button>

          {!compact ? (
            tokens.map((tok) => (
              typeof tok === 'string' ? (
                <span key={tok} className="page-ellipsis">…</span>
              ) : (
                <button
                  key={tok}
                  type="button"
                  className={`page-btn tnum ${tok === safePage ? 'active' : ''}`}
                  onClick={() => onPageChange(tok)}
                  aria-current={tok === safePage ? 'page' : undefined}
                >
                  {tok + 1}
                </button>
              )
            ))
          ) : (
            <span className="page-compact-label tnum">
              {safePage + 1} / {totalPages}
            </span>
          )}

          <button
            type="button"
            className="page-btn"
            disabled={safePage >= totalPages - 1}
            onClick={() => onPageChange(Math.min(totalPages - 1, safePage + 1))}
            title="Next page"
            aria-label="Next page"
          >
            <ChevronRight size={14} />
          </button>
          {!compact && (
            <button
              type="button"
              className="page-btn"
              disabled={safePage >= totalPages - 1}
              onClick={() => onPageChange(totalPages - 1)}
              title="Last page"
              aria-label="Last page"
            >
              <ChevronsRight size={14} />
            </button>
          )}
        </div>
      )}
    </div>
  );
}
