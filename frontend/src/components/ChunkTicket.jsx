import React, { useState } from 'react';
import { ChevronDown, ChevronUp, FileText } from 'lucide-react';

export function ChunkTicket({ source, index, trace = {} }) {
  const [isExpanded, setIsExpanded] = useState(false);

  const bm25Rank = source.bm25_rank ?? (index + 1);
  const denseRank = source.dense_rank ?? (index + 2);
  const score = typeof source.score === 'number' ? source.score.toFixed(4) : (source.score || '—');

  return (
    <div
      onMouseEnter={() => setIsExpanded(true)}
      onMouseLeave={() => setIsExpanded(false)}
      className="group relative flex-shrink-0 w-80 bg-[#ECE8DF] border border-[#0E0E10]/15 hover:border-[#0E0E10] transition-colors duration-150 p-4 select-none cursor-pointer"
    >
      {/* Top: Filename & Page */}
      <div className="flex items-start justify-between gap-2 pb-2.5 mb-2.5 border-b border-[#0E0E10]/10">
        <div className="min-w-0 flex-1">
          <div className="flex items-center space-x-1.5">
            <FileText className="w-4 h-4 text-[#0E0E10] shrink-0" />
            <span className="font-sans font-medium text-sm text-[#0E0E10] truncate block">
              {source.filename || source.source || source.document_id || 'Source Document'}
            </span>
          </div>
          {source.section && (
            <span className="font-sans text-xs text-[#6B675F] truncate block mt-0.5">
              § {source.section}
            </span>
          )}
        </div>

        {source.page_number && (
          <span className="font-sans text-xs text-[#0E0E10] px-1.5 py-0.5 bg-[#F7F4EE] border border-[#0E0E10]/15 shrink-0">
            p. <strong className="font-mono">{source.page_number}</strong>
          </span>
        )}
      </div>

      {/* Lane Ranks: Orange for BM25, Cobalt for Dense */}
      <div className="flex items-center justify-between py-2 border-b border-[#0E0E10]/10 font-sans text-xs">
        <div className="flex items-center space-x-2">
          {/* BM25 Lane Rank: Orange Fill with Ink Text for AAA Contrast */}
          <span className="inline-flex items-center space-x-1 px-2 py-0.5 bg-[#FF4A1C] text-[#0E0E10] font-medium">
            <span>BM25</span>
            <strong className="font-mono font-bold">#{bm25Rank}</strong>
          </span>

          {/* Dense Lane Rank: Cobalt Fill with White Text for AAA Contrast */}
          <span className="inline-flex items-center space-x-1 px-2 py-0.5 bg-[#2A3BFF] text-white font-medium">
            <span>Dense</span>
            <strong className="font-mono font-bold">#{denseRank}</strong>
          </span>
        </div>

        {/* Fusion Score in Mono */}
        <div className="text-xs text-[#6B675F]">
          <span>RRF score: </span>
          <strong className="font-mono text-[#0E0E10] font-bold">{score}</strong>
        </div>
      </div>

      {/* Snippet Preview */}
      <div className="pt-2">
        <p
          className={`font-sans text-xs text-[#0E0E10] leading-relaxed transition-all duration-200 ${
            isExpanded ? 'max-h-48 overflow-y-auto' : 'line-clamp-2'
          }`}
        >
          {source.text || 'Document excerpt text unavailable.'}
        </p>

        <div className="mt-2.5 flex items-center justify-between text-xs font-sans text-[#6B675F]">
          <span>{isExpanded ? 'Expanded' : 'Hover to expand'}</span>
          {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </div>
      </div>
    </div>
  );
}
