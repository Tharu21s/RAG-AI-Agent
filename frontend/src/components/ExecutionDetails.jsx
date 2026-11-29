import React, { useState } from 'react';
import {
  X,
  Sliders,
  Layers,
  Database,
  Copy,
  Check,
  Cpu,
  ArrowRight,
  ShieldAlert,
  Info,
  Activity,
  FileText,
  Clock,
  Sparkles,
  GitBranch,
} from 'lucide-react';
import {
  formatLatency,
  formatScore,
  formatScorePercent,
  getPlannerBadge,
} from '../utils/formatters';

export function ExecutionDetails({ details, isOpen, onClose }) {
  const [activeTab, setActiveTab] = useState('overview');
  const [copied, setCopied] = useState(false);

  if (!isOpen || !details) return null;

  const trace = details.trace || {};
  const generation = details.generation || {};
  const bestMatch = details.best_match || {};
  const sources = details.sources || [];
  const plannerBadge = getPlannerBadge(details.planner_decision);
  const usedFallback = Boolean(details.used_fallback_tool);

  const handleCopyJson = () => {
    navigator.clipboard.writeText(JSON.stringify(details, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Scores for visual meters
  const semanticScores = trace.semantic_top_k_scores || [];
  const bm25Scores = trace.bm25_top_k_scores || [];
  const rrfScores = trace.rrf_top_k_scores || [];
  const topSemantic = semanticScores.length > 0 ? semanticScores[0] : null;
  const topBm25 = bm25Scores.length > 0 ? bm25Scores[0] : null;
  const topRrf = rrfScores.length > 0 ? rrfScores[0] : null;

  return (
    <aside className="w-[420px] bg-[#0A0C10] border-l border-white/[0.08] flex flex-col h-full shrink-0 select-none shadow-2xl z-20">
      {/* Header */}
      <div className="p-3.5 border-b border-white/[0.06] flex items-center justify-between bg-[#0D1015]">
        <div className="flex items-center space-x-2">
          <div className="w-6 h-6 rounded-lg bg-[#7C8CFF]/10 border border-[#7C8CFF]/20 flex items-center justify-center text-[#7C8CFF]">
            <Activity className="w-3.5 h-3.5" />
          </div>
          <div>
            <h2 className="font-semibold text-xs tracking-tight text-white flex items-center space-x-1.5">
              <span>OBSERVABILITY TRACE</span>
              <span className="w-1.5 h-1.5 rounded-full bg-[#29C995] shadow-[0_0_6px_#29C995]" />
            </h2>
          </div>
        </div>

        <button
          onClick={onClose}
          className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-white/[0.06] transition cursor-pointer"
          title="Close observability drawer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-white/[0.06] bg-[#08090C] text-[11px] font-mono">
        <button
          onClick={() => setActiveTab('overview')}
          className={`flex-1 py-2 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'overview'
              ? 'border-[#7C8CFF] text-[#7C8CFF] bg-white/[0.02]'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          Overview
        </button>
        <button
          onClick={() => setActiveTab('rankings')}
          className={`flex-1 py-2 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'rankings'
              ? 'border-[#7C8CFF] text-[#7C8CFF] bg-white/[0.02]'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          Rankings ({trace.prioritized_rankings?.length || 0})
        </button>
        <button
          onClick={() => setActiveTab('rewriting')}
          className={`flex-1 py-2 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'rewriting'
              ? 'border-[#7C8CFF] text-[#7C8CFF] bg-white/[0.02]'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          Rewriting
        </button>
        <button
          onClick={() => setActiveTab('raw')}
          className={`flex-1 py-2 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'raw'
              ? 'border-[#7C8CFF] text-[#7C8CFF] bg-white/[0.02]'
              : 'border-transparent text-slate-400 hover:text-slate-200'
          }`}
        >
          JSON
        </button>
      </div>

      {/* Content Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs font-sans">
        {activeTab === 'overview' && (
          <>
            {/* Top Stat Meters */}
            <div className="grid grid-cols-2 gap-2">
              <div className="p-3 bg-[#0D1015] rounded-xl border border-white/[0.07]">
                <span className="text-[10px] font-mono font-medium text-slate-500 uppercase block mb-1">
                  Strategy
                </span>
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-medium border ${plannerBadge.color}`}
                >
                  <span className={`w-1.5 h-1.5 rounded-full mr-1.5 ${plannerBadge.dot}`} />
                  {plannerBadge.label}
                </span>
              </div>

              <div className="p-3 bg-[#0D1015] rounded-xl border border-white/[0.07]">
                <span className="text-[10px] font-mono font-medium text-slate-500 uppercase block mb-1">
                  Total Latency
                </span>
                <span className="font-mono text-xs text-white font-semibold">
                  {formatLatency(trace.latency_ms)}
                </span>
              </div>
            </div>

            {/* Fallback & Confidence Gauge */}
            <div className="p-3.5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Confidence Gate</span>
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-mono font-medium border ${
                    usedFallback
                      ? 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30'
                      : 'bg-[#29C995]/10 text-[#29C995] border-[#29C995]/30'
                  }`}
                >
                  {usedFallback ? 'Threshold Fallback' : 'Threshold Passed (≥0.40)'}
                </span>
              </div>

              {bestMatch.score !== undefined && (
                <div>
                  <div className="flex justify-between text-[10px] font-mono text-slate-400 mb-1">
                    <span>Top Candidate Score</span>
                    <span className="text-[#7C8CFF] font-semibold">{formatScore(bestMatch.score)}</span>
                  </div>
                  <div className="w-full bg-white/[0.06] h-1.5 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-300 ${
                        usedFallback
                          ? 'bg-[#E9B65C]'
                          : 'bg-gradient-to-r from-[#7C8CFF] to-[#35C9E8]'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(8, formatScorePercent(bestMatch.score)))}%` }}
                    />
                  </div>
                </div>
              )}

              {trace.reasoning && (
                <p className="text-[11px] text-slate-400 font-mono pt-2 border-t border-white/[0.05] leading-relaxed">
                  {trace.reasoning}
                </p>
              )}
            </div>

            {/* LLM Generation Observability Card */}
            <div className="p-3.5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-2">
              <div className="flex items-center justify-between border-b border-white/[0.05] pb-2">
                <span className="text-[10px] font-mono font-medium text-slate-400 uppercase tracking-wider flex items-center space-x-1.5">
                  <Sparkles className="w-3 h-3 text-[#7C8CFF]" />
                  <span>LLM Generation Diagnostic</span>
                </span>
                <span className="text-[10px] font-mono text-[#29C995] bg-[#29C995]/10 px-2 py-0.5 rounded border border-[#29C995]/30">
                  {generation.status || 'success'}
                </span>
              </div>

              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between text-slate-400">
                  <span>Model:</span>
                  <span className="font-mono text-slate-200">{generation.model || 'qwen3.5:4b'}</span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Inference Latency:</span>
                  <span className="font-mono text-slate-200">{formatLatency(generation.latency_ms)}</span>
                </div>
                {generation.finish_reason && (
                  <div className="flex justify-between text-slate-400">
                    <span>Finish Reason:</span>
                    <span className="font-mono text-slate-200">{generation.finish_reason}</span>
                  </div>
                )}
                {generation.prompt_tokens && (
                  <div className="flex justify-between text-slate-400">
                    <span>Prompt Tokens:</span>
                    <span className="font-mono text-slate-200">{generation.prompt_tokens}</span>
                  </div>
                )}
                {generation.eval_tokens && (
                  <div className="flex justify-between text-slate-400">
                    <span>Completion Tokens:</span>
                    <span className="font-mono text-slate-200">{generation.eval_tokens}</span>
                  </div>
                )}
              </div>
            </div>

            {/* Top Match Preview */}
            <div className="p-3.5 bg-[#0D1015] rounded-xl border border-white/[0.07]">
              <div className="flex items-center justify-between mb-2">
                <span className="text-[10px] font-mono font-medium text-slate-400 uppercase tracking-wider">
                  Top Matched Passage
                </span>
                <span className="font-mono text-[9px] text-slate-400 bg-white/[0.04] px-1.5 py-0.5 rounded border border-white/[0.06]">
                  Source: {bestMatch.source || 'local'}
                </span>
              </div>

              {bestMatch.text ? (
                <p className="text-[11px] text-slate-300 font-mono bg-[#08090C] p-2.5 rounded-lg border border-white/[0.05] line-clamp-4 leading-relaxed">
                  "{bestMatch.text}"
                </p>
              ) : (
                <p className="text-slate-500 text-[11px]">No passage text recorded.</p>
              )}
            </div>
          </>
        )}

        {activeTab === 'rankings' && (
          <div className="space-y-3">
            {/* Retriever Comparison Bars */}
            <div className="p-3 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-2">
              <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block">
                Retriever Peak Score Comparison
              </span>

              <div className="space-y-1.5 text-[11px] font-mono">
                <div className="flex justify-between text-[#35C9E8]">
                  <span>Dense (ChromaDB):</span>
                  <span>{topSemantic !== null ? formatScore(topSemantic) : 'N/A'}</span>
                </div>
                <div className="flex justify-between text-[#E9B65C]">
                  <span>Lexical (BM25):</span>
                  <span>{topBm25 !== null ? formatScore(topBm25) : 'N/A'}</span>
                </div>
                <div className="flex justify-between text-[#7C8CFF]">
                  <span>Consensus (RRF):</span>
                  <span>{topRrf !== null ? formatScore(topRrf) : 'N/A'}</span>
                </div>
              </div>
            </div>

            {/* Candidates List */}
            {(!trace.prioritized_rankings || trace.prioritized_rankings.length === 0) ? (
              <div className="text-center py-8 text-slate-500 font-mono text-xs">
                No retrieval candidates generated for this turn.
              </div>
            ) : (
              trace.prioritized_rankings.map((item, index) => (
                <div
                  key={index}
                  className="p-3 bg-[#0D1015] rounded-xl border border-white/[0.07] hover:border-white/[0.14] transition"
                >
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="font-mono font-bold text-xs text-[#7C8CFF]">Rank #{item.rank}</span>
                    <span className="font-mono text-[10px] text-slate-300 bg-white/[0.05] px-2 py-0.5 rounded border border-white/[0.08]">
                      Score: {formatScore(item.score)}
                    </span>
                  </div>

                  <p className="text-[11px] text-slate-300 font-mono line-clamp-3 leading-relaxed italic">
                    "{item.text}"
                  </p>

                  {item.metadata && (
                    <div className="mt-2 pt-2 border-t border-white/[0.04] flex flex-wrap gap-2 text-[10px] text-slate-400 font-mono">
                      {item.metadata.section && (
                        <span className="bg-white/[0.04] px-1.5 py-0.5 rounded text-[#7C8CFF] border border-white/[0.06]">
                          Section: {item.metadata.section}
                        </span>
                      )}
                      {item.metadata.filename && (
                        <span className="bg-white/[0.04] px-1.5 py-0.5 rounded text-slate-400 border border-white/[0.06]">
                          {item.metadata.filename}
                        </span>
                      )}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        )}

        {activeTab === 'rewriting' && (
          <div className="space-y-3">
            <div className="p-3.5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono font-medium text-slate-400 uppercase tracking-wider flex items-center space-x-1.5">
                  <GitBranch className="w-3.5 h-3.5 text-[#7C8CFF]" />
                  <span>Contextual Follow-up</span>
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-mono font-medium border ${
                    trace.is_followup
                      ? 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30'
                      : 'bg-white/[0.05] text-slate-400 border-white/[0.08]'
                  }`}
                >
                  {trace.is_followup ? 'Contextual Follow-up' : 'Standalone Query'}
                </span>
              </div>

              {/* Original User Query */}
              <div>
                <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                  Original User Query
                </span>
                <div className="p-2.5 bg-[#08090C] rounded-lg border border-white/[0.06] text-xs text-slate-200 font-mono">
                  "{trace.original_query || 'N/A'}"
                </div>
              </div>

              {/* Rewritten Standalone Query */}
              {trace.rewritten_query && trace.rewritten_query !== trace.original_query ? (
                <div>
                  <span className="text-[10px] font-mono text-[#7C8CFF] uppercase block mb-1">
                    Rewritten Standalone Search Query
                  </span>
                  <div className="p-2.5 bg-[#7C8CFF]/10 rounded-lg border border-[#7C8CFF]/30 text-xs text-[#7C8CFF] font-mono">
                    "{trace.rewritten_query}"
                  </div>
                  <p className="text-[10px] text-slate-500 mt-1 font-mono">
                    Pronouns & references resolved from prior conversation history before retrieval.
                  </p>
                </div>
              ) : (
                <div className="text-[11px] text-slate-500 font-mono">
                  No query rewriting required. Query was treated as self-contained.
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'raw' && (
          <div className="space-y-2">
            <div className="flex justify-between items-center">
              <span className="text-slate-400 text-[10px] font-mono uppercase">Full Response JSON</span>
              <button
                onClick={handleCopyJson}
                className="flex items-center space-x-1 px-2.5 py-1 rounded-lg bg-white/[0.05] hover:bg-white/[0.1] text-slate-300 transition text-[10px] font-mono cursor-pointer border border-white/[0.08]"
              >
                {copied ? (
                  <>
                    <Check className="w-3 h-3 text-[#29C995] mr-1" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3 mr-1" />
                    <span>Copy JSON</span>
                  </>
                )}
              </button>
            </div>

            <pre className="p-3 bg-[#08090C] rounded-xl border border-white/[0.06] text-[10px] font-mono text-[#7C8CFF] overflow-x-auto max-h-[500px] leading-relaxed">
              {JSON.stringify(details, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </aside>
  );
}
