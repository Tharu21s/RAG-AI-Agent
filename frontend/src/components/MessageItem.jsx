import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  User,
  Sliders,
  FileText,
  Clock,
  ShieldAlert,
  Sparkles,
  Copy,
  Check,
  ChevronDown,
  ChevronUp,
  Cpu,
  Layers,
  ExternalLink,
} from 'lucide-react';
import {
  formatLatency,
  formatScore,
  formatScorePercent,
  getPlannerBadge,
} from '../utils/formatters';

export function MessageItem({ message, onInspectTrace, onInspectSource }) {
  const isUser = message.role === 'user';
  const [copied, setCopied] = useState(false);

  const handleCopyContent = () => {
    navigator.clipboard.writeText(message.content || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  if (isUser) {
    return (
      <div className="flex justify-end mb-6">
        <div className="flex items-start max-w-2xl space-x-2.5">
          <div className="bg-[#151A22] border border-white/[0.08] text-[#F1F3F7] px-4 py-3 rounded-2xl rounded-tr-none text-sm leading-relaxed shadow-subtle">
            {message.content}
          </div>
          <div className="w-7 h-7 rounded-lg bg-white/[0.05] border border-white/[0.08] flex items-center justify-center text-slate-300 shrink-0">
            <User className="w-3.5 h-3.5" />
          </div>
        </div>
      </div>
    );
  }

  // Assistant Message (Editorial breathing layout)
  const plannerBadge = getPlannerBadge(message.planner_decision);
  const latency = message.trace?.latency_ms ?? message.generation?.latency_ms;
  const sources = message.sources || [];
  const usedFallback = Boolean(message.used_fallback_tool);
  const bestScore = message.best_match?.score;

  return (
    <div className="flex items-start max-w-4xl mb-8 space-x-3.5 group">
      {/* Bot Icon */}
      <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-[#7C8CFF] to-[#35C9E8] flex items-center justify-center text-white shrink-0 shadow-[0_0_12px_rgba(124,140,255,0.25)] mt-0.5">
        <Cpu className="w-3.5 h-3.5" />
      </div>

      <div className="flex-1 space-y-3">
        {/* Assistant Observability Header Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-white/[0.05] text-xs">
          <div className="flex flex-wrap items-center gap-2">
            {/* Model Pill */}
            <span className="inline-flex items-center px-2 py-0.5 rounded-md font-mono text-[10px] bg-white/[0.04] text-slate-300 border border-white/[0.07]">
              <Sparkles className="w-2.5 h-2.5 mr-1 text-[#7C8CFF]" />
              {message.generation?.model || 'qwen3.5:4b'}
            </span>

            {/* Planner Strategy Pill */}
            <span
              className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-[10px] font-medium border ${plannerBadge.color}`}
            >
              <span className={`w-1.5 h-1.5 rounded-full mr-1.5 ${plannerBadge.dot}`} />
              {plannerBadge.pillLabel}
            </span>

            {/* Top Match Score */}
            {bestScore !== undefined && (
              <span className="font-mono text-[10px] text-slate-400 bg-white/[0.03] px-2 py-0.5 rounded border border-white/[0.05]">
                Score: <span className="text-[#7C8CFF] font-semibold">{formatScore(bestScore)}</span>
              </span>
            )}

            {/* Fallback Warning Pill */}
            {usedFallback && (
              <span className="inline-flex items-center px-2 py-0.5 rounded-md text-[10px] font-medium bg-[#E9B65C]/10 text-[#E9B65C] border border-[#E9B65C]/30 shadow-[0_0_8px_rgba(233,182,92,0.15)]">
                <ShieldAlert className="w-3 h-3 mr-1" />
                Pinecone Fallback
              </span>
            )}
          </div>

          <div className="flex items-center space-x-2 text-slate-400">
            {latency !== undefined && (
              <span className="inline-flex items-center text-[10px] font-mono text-slate-400">
                <Clock className="w-2.5 h-2.5 mr-1 text-slate-500" />
                {formatLatency(latency)}
              </span>
            )}

            {/* Copy Answer Button */}
            <button
              onClick={handleCopyContent}
              title="Copy answer"
              className="p-1 rounded hover:bg-white/[0.06] text-slate-400 hover:text-slate-200 transition cursor-pointer"
            >
              {copied ? <Check className="w-3 h-3 text-[#29C995]" /> : <Copy className="w-3 h-3" />}
            </button>

            {/* Execution Details Drawer Trigger */}
            <button
              onClick={() => onInspectTrace && onInspectTrace(message)}
              className="inline-flex items-center space-x-1 px-2 py-0.5 rounded bg-white/[0.05] hover:bg-white/[0.1] text-slate-300 hover:text-white border border-white/[0.08] transition text-[10px] font-mono cursor-pointer"
              title="Inspect planner trace and diagnostic rankings"
            >
              <Sliders className="w-2.5 h-2.5 text-[#7C8CFF] mr-1" />
              <span>Trace</span>
            </button>
          </div>
        </div>

        {/* Content Body */}
        <div className="prose-ai text-slate-100">
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>

        {/* Attributed Source Citations */}
        {sources.length > 0 && (
          <div className="mt-3 pt-3 border-t border-white/[0.06]">
            <div className="text-[10px] font-mono font-medium text-slate-400 uppercase tracking-wider mb-2 flex items-center justify-between">
              <span className="flex items-center space-x-1.5">
                <FileText className="w-3 h-3 text-[#7C8CFF]" />
                <span>Grounded Citations ({sources.length})</span>
              </span>
              <span className="text-slate-500 text-[9px] font-normal">Click citation to inspect chunk</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {sources.map((src, idx) => {
                const scorePercent = formatScorePercent(src.normalized_score ?? src.score);
                return (
                  <div
                    key={idx}
                    onClick={() => onInspectSource && onInspectSource(src)}
                    className="p-2.5 rounded-xl bg-[#0D1015] border border-white/[0.06] hover:border-[#7C8CFF]/50 transition cursor-pointer group shadow-subtle"
                  >
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="font-medium text-slate-200 text-xs truncate max-w-[170px]" title={src.filename}>
                        {src.filename || `Document #${idx + 1}`}
                      </span>
                      <span className="font-mono text-[9px] text-[#7C8CFF] bg-[#7C8CFF]/10 px-1.5 py-0.5 rounded border border-[#7C8CFF]/20">
                        {formatScore(src.score)}
                      </span>
                    </div>

                    {/* Progress Bar for Score */}
                    <div className="w-full bg-white/[0.05] h-1 rounded-full mb-1.5 overflow-hidden">
                      <div
                        className="bg-gradient-to-r from-[#7C8CFF] to-[#35C9E8] h-full rounded-full"
                        style={{ width: `${Math.min(100, Math.max(10, scorePercent))}%` }}
                      />
                    </div>

                    <div className="flex items-center justify-between text-[10px] text-slate-400 font-mono">
                      <span>Sec: {src.section || 'General'}</span>
                      <span className="text-[#7C8CFF] opacity-0 group-hover:opacity-100 transition flex items-center space-x-0.5">
                        <span>Inspect</span>
                        <ExternalLink className="w-2.5 h-2.5" />
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
