import React, { useState } from 'react';
import {
  X,
  FileText,
  Copy,
  Check,
  Layers,
  Sparkles,
  ExternalLink,
  Hash,
  Activity,
} from 'lucide-react';
import { formatScore, formatScorePercent } from '../utils/formatters';

export function SourceInspectorModal({ source, isOpen, onClose }) {
  const [copied, setCopied] = useState(false);

  if (!isOpen || !source) return null;

  const handleCopyText = () => {
    navigator.clipboard.writeText(source.text || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const scorePercent = formatScorePercent(source.normalized_score ?? source.score);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm select-none">
      <div className="w-full max-w-lg bg-[#0E1118] border border-white/[0.1] rounded-2xl shadow-elevated overflow-hidden flex flex-col max-h-[85vh]">
        {/* Modal Header */}
        <div className="p-4 border-b border-white/[0.07] flex items-center justify-between bg-[#11151C]">
          <div className="flex items-center space-x-2.5">
            <div className="w-7 h-7 rounded-lg bg-[#7C8CFF]/10 border border-[#7C8CFF]/20 text-[#7C8CFF] flex items-center justify-center">
              <FileText className="w-3.5 h-3.5" />
            </div>
            <div>
              <h3 className="font-semibold text-xs text-white">Knowledge Source Citation</h3>
              <p className="text-[10px] text-slate-400 font-mono">Grounded context chunk</p>
            </div>
          </div>

          <button
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-white/[0.06] transition cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-5 overflow-y-auto space-y-4 text-xs">
          {/* Metadata Grid */}
          <div className="grid grid-cols-2 gap-2.5">
            <div className="p-3 rounded-xl bg-[#151A22] border border-white/[0.06]">
              <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                Document File
              </span>
              <span className="font-semibold text-white truncate block">
                {source.filename || 'Direct Document Context'}
              </span>
            </div>

            <div className="p-3 rounded-xl bg-[#151A22] border border-white/[0.06]">
              <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                Section Heading
              </span>
              <span className="font-semibold text-[#7C8CFF] font-mono truncate block">
                {source.section || 'General Content'}
              </span>
            </div>
          </div>

          {/* Score & Retrieval Method */}
          <div className="p-3.5 rounded-xl bg-[#151A22] border border-white/[0.06] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-slate-300 font-medium">Relevance Scoring</span>
              <span className="font-mono text-xs text-[#7C8CFF] font-bold">
                {formatScore(source.score)}
              </span>
            </div>

            <div className="w-full bg-white/[0.06] h-1.5 rounded-full overflow-hidden">
              <div
                className="bg-gradient-to-r from-[#7C8CFF] to-[#35C9E8] h-full rounded-full transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(10, scorePercent))}%` }}
              />
            </div>

            <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 pt-1">
              <span>Scoring Method: {source.score_type || 'Consensus RRF'}</span>
              {source.page_number && <span>Page: {source.page_number}</span>}
              {source.chunk_index !== undefined && <span>Chunk Index: #{source.chunk_index}</span>}
            </div>
          </div>

          {/* Full Chunk Text Snippet */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10px] font-mono font-medium text-slate-400 uppercase">
                Attributed Chunk Text
              </span>
              <button
                onClick={handleCopyText}
                className="flex items-center space-x-1 text-[10px] font-mono text-slate-400 hover:text-white transition cursor-pointer"
              >
                {copied ? <Check className="w-3 h-3 text-[#29C995]" /> : <Copy className="w-3 h-3" />}
                <span>{copied ? 'Copied' : 'Copy Text'}</span>
              </button>
            </div>

            <div className="p-3.5 rounded-xl bg-[#08090C] border border-white/[0.07] text-[11px] font-mono text-slate-300 leading-relaxed whitespace-pre-wrap max-h-64 overflow-y-auto">
              {source.text}
            </div>
          </div>
        </div>

        {/* Modal Footer */}
        <div className="p-3 border-t border-white/[0.06] bg-[#11151C] flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-white/[0.06] hover:bg-white/[0.1] text-slate-200 text-xs font-medium border border-white/[0.08] transition cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
