import React, { useState } from 'react';
import { X, Copy, Check } from 'lucide-react';

export function SourceInspectorModal({ source, isOpen, onClose }) {
  const [copied, setCopied] = useState(false);

  if (!isOpen || !source) return null;

  const handleCopyText = () => {
    navigator.clipboard.writeText(source.text || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const score = typeof source.score === 'number' ? source.score.toFixed(4) : (source.score || '—');

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#0E0E10]/60 select-none">
      <div className="w-full max-w-xl bg-[#F7F4EE] border-2 border-[#0E0E10] shadow-2xl flex flex-col max-h-[85vh]">
        {/* Header */}
        <div className="p-5 border-b-2 border-[#0E0E10] flex items-center justify-between">
          <div>
            <h3 className="font-display font-bold text-xl text-[#0E0E10]">
              Source excerpt
            </h3>
            <p className="font-sans text-sm text-[#6B675F] mt-0.5">
              Grounded context chunk from local archive
            </p>
          </div>

          <button
            onClick={onClose}
            className="p-1.5 text-[#6B675F] hover:text-[#0E0E10] hover:bg-[#ECE8DF] transition cursor-pointer"
            aria-label="Close modal"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Body */}
        <div className="p-6 overflow-y-auto space-y-5 font-sans">
          {/* Metadata */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-[#0E0E10]/10">
            <div>
              <span className="text-xs text-[#6B675F] block mb-1">Document filename</span>
              <span className="font-medium text-base text-[#0E0E10] block truncate">
                {source.filename || 'Document'}
              </span>
            </div>

            <div>
              <span className="text-xs text-[#6B675F] block mb-1">Section</span>
              <span className="font-medium text-base text-[#0E0E10] block truncate">
                {source.section || 'General content'}
              </span>
            </div>
          </div>

          {/* Scoring Info */}
          <div className="flex flex-wrap items-center justify-between gap-3 text-sm text-[#6B675F] pb-4 border-b border-[#0E0E10]/10">
            <div>
              <span>Relevance score: </span>
              <strong className="font-mono text-[#0E0E10] text-base">{score}</strong>
            </div>

            {source.page_number && (
              <div>
                <span>Page: </span>
                <strong className="font-mono text-[#0E0E10]">{source.page_number}</strong>
              </div>
            )}

            {source.chunk_index !== undefined && (
              <div>
                <span>Chunk: </span>
                <strong className="font-mono text-[#0E0E10]">#{source.chunk_index}</strong>
              </div>
            )}
          </div>

          {/* Full Excerpt Text */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs text-[#6B675F]">Chunk text</span>
              <button
                onClick={handleCopyText}
                className="inline-flex items-center space-x-1 text-xs text-[#6B675F] hover:text-[#0E0E10] underline underline-offset-4 cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-[#2A3BFF]" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy chunk'}</span>
              </button>
            </div>

            <div className="p-4 bg-[#ECE8DF] border border-[#0E0E10]/15 text-sm text-[#0E0E10] leading-relaxed max-h-60 overflow-y-auto whitespace-pre-wrap select-text">
              {source.text || 'No text content available.'}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="p-4 border-t-2 border-[#0E0E10] flex justify-end bg-[#ECE8DF]">
          <button
            onClick={onClose}
            className="px-5 py-2 bg-[#0E0E10] text-[#ECE8DF] hover:bg-[#FF4A1C] hover:text-[#0E0E10] font-sans text-sm font-medium transition-colors cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
