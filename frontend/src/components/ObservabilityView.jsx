import React, { useState } from 'react';
import {
  Activity,
  Sliders,
  Layers,
  Database,
  Copy,
  Check,
  Cpu,
  ArrowRight,
  ShieldAlert,
  Info,
  Clock,
  Sparkles,
  GitBranch,
  Search,
  FileText,
  BarChart2,
  Terminal,
} from 'lucide-react';
import {
  formatLatency,
  formatScore,
  formatScorePercent,
  getPlannerBadge,
} from '../utils/formatters';

export function ObservabilityView({ details, conversations, onSelectDetails }) {
  const [activeTab, setActiveTab] = useState('overview');
  const [copied, setCopied] = useState(false);
  const [jsonFilter, setJsonFilter] = useState('');

  const trace = details?.trace || {};
  const generation = details?.generation || {};
  const bestMatch = details?.best_match || {};
  const sources = details?.sources || [];
  const plannerBadge = getPlannerBadge(details?.planner_decision);
  const usedFallback = Boolean(details?.used_fallback_tool);

  const handleCopyJson = () => {
    navigator.clipboard.writeText(JSON.stringify(details || {}, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Peak scores
  const semanticScores = trace.semantic_top_k_scores || [];
  const bm25Scores = trace.bm25_top_k_scores || [];
  const rrfScores = trace.rrf_top_k_scores || [];
  const topSemantic = semanticScores.length > 0 ? semanticScores[0] : null;
  const topBm25 = bm25Scores.length > 0 ? bm25Scores[0] : null;
  const topRrf = rrfScores.length > 0 ? rrfScores[0] : null;

  return (
    <div className="flex-1 flex flex-col h-screen bg-[#08090C] bg-grid-technical overflow-y-auto select-none">
      {/* Top Observability Bar */}
      <header className="h-13 border-b border-white/[0.06] bg-[#0A0C10]/90 backdrop-blur-md px-6 flex items-center justify-between shrink-0">
        <div className="flex items-center space-x-3">
          <div className="w-7 h-7 rounded-lg bg-[#7C8CFF]/10 border border-[#7C8CFF]/20 text-[#7C8CFF] flex items-center justify-center">
            <Activity className="w-4 h-4" />
          </div>
          <div>
            <h2 className="font-semibold text-xs tracking-tight text-white uppercase flex items-center space-x-2">
              <span>Agent Observability & Execution Analytics</span>
              <span className="w-1.5 h-1.5 rounded-full bg-[#29C995] shadow-[0_0_6px_#29C995]" />
            </h2>
          </div>
        </div>

        <div className="flex items-center space-x-3 text-xs font-mono">
          {details?.conversation_id && (
            <span className="text-slate-400 bg-white/[0.04] px-2 py-0.5 rounded border border-white/[0.06] truncate max-w-xs">
              Thread: {details.conversation_id}
            </span>
          )}
        </div>
      </header>

      <div className="p-6 md:p-8 max-w-6xl mx-auto w-full space-y-6">
        {/* If no details are selected, show empty prompt */}
        {!details ? (
          <div className="text-center py-20 bg-[#0D1015] border border-white/[0.06] rounded-2xl p-8">
            <Activity className="w-10 h-10 text-slate-500 mx-auto mb-3" />
            <h3 className="font-semibold text-sm text-white mb-1">No Active Execution Trace</h3>
            <p className="text-xs text-slate-400 max-w-md mx-auto mb-4 font-mono">
              Execute a query in the Chat Workspace to inspect real-time planner routing, BM25 vs Dense ranking scores, Reciprocal Rank Fusion, and Ollama generation latency.
            </p>
          </div>
        ) : (
          <>
            {/* Top Metric Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle">
                <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                  Planner Decision
                </span>
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium border ${plannerBadge.color}`}
                >
                  <span className={`w-1.5 h-1.5 rounded-full mr-1.5 ${plannerBadge.dot}`} />
                  {plannerBadge.label}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle">
                <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                  Total Latency
                </span>
                <span className="font-mono text-sm text-white font-bold">
                  {formatLatency(trace.latency_ms)}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5 font-mono">
                  LLM: {formatLatency(generation.latency_ms)}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle">
                <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                  Confidence Score
                </span>
                <span className="font-mono text-sm text-[#7C8CFF] font-bold">
                  {formatScore(bestMatch.score)}
                </span>
                <span className="text-[10px] text-slate-500 block mt-0.5 font-mono">
                  Origin: {bestMatch.source || 'local'}
                </span>
              </div>

              <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle">
                <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                  Confidence Gate
                </span>
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded text-[10px] font-mono font-medium border ${
                    usedFallback
                      ? 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30'
                      : 'bg-[#29C995]/10 text-[#29C995] border-[#29C995]/30'
                  }`}
                >
                  {usedFallback ? 'Pinecone Fallback' : 'Passed (≥0.40)'}
                </span>
              </div>
            </div>

            {/* Navigation Tabs */}
            <div className="flex border-b border-white/[0.06] text-xs font-mono space-x-6">
              <button
                onClick={() => setActiveTab('overview')}
                className={`pb-2.5 font-medium border-b-2 transition cursor-pointer ${
                  activeTab === 'overview'
                    ? 'border-[#7C8CFF] text-[#7C8CFF]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                Pipeline Overview
              </button>
              <button
                onClick={() => setActiveTab('rankings')}
                className={`pb-2.5 font-medium border-b-2 transition cursor-pointer ${
                  activeTab === 'rankings'
                    ? 'border-[#7C8CFF] text-[#7C8CFF]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                Retrieval & RRF Rankings ({trace.prioritized_rankings?.length || 0})
              </button>
              <button
                onClick={() => setActiveTab('rewriting')}
                className={`pb-2.5 font-medium border-b-2 transition cursor-pointer ${
                  activeTab === 'rewriting'
                    ? 'border-[#7C8CFF] text-[#7C8CFF]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                Query Resolution
              </button>
              <button
                onClick={() => setActiveTab('generation')}
                className={`pb-2.5 font-medium border-b-2 transition cursor-pointer ${
                  activeTab === 'generation'
                    ? 'border-[#7C8CFF] text-[#7C8CFF]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                LLM Generation
              </button>
              <button
                onClick={() => setActiveTab('raw')}
                className={`pb-2.5 font-medium border-b-2 transition cursor-pointer ${
                  activeTab === 'raw'
                    ? 'border-[#7C8CFF] text-[#7C8CFF]'
                    : 'border-transparent text-slate-400 hover:text-slate-200'
                }`}
              >
                Raw JSON
              </button>
            </div>

            {/* Tab 1: Overview */}
            {activeTab === 'overview' && (
              <div className="space-y-4">
                <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-3">
                  <h3 className="font-semibold text-xs text-white uppercase tracking-tight flex items-center space-x-2">
                    <Sliders className="w-3.5 h-3.5 text-[#7C8CFF]" />
                    <span>Planner Decision & Routing Rationale</span>
                  </h3>

                  <p className="text-xs text-slate-300 font-mono leading-relaxed bg-[#11151C] p-3 rounded-lg border border-white/[0.05]">
                    {trace.reasoning || 'No specific reasoning recorded.'}
                  </p>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 text-xs">
                    <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                      <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                        Original Query
                      </span>
                      <span className="text-slate-200 font-mono text-[11px]">
                        "{trace.original_query || 'N/A'}"
                      </span>
                    </div>

                    <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                      <span className="text-[10px] font-mono text-slate-500 uppercase block mb-1">
                        Effective Search Query
                      </span>
                      <span className="text-[#7C8CFF] font-mono text-[11px]">
                        "{trace.rewritten_query || trace.original_query || 'N/A'}"
                      </span>
                    </div>
                  </div>
                </div>

                {/* Top Matched Chunk Card */}
                <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="font-semibold text-xs text-white uppercase tracking-tight">
                      Highest-Ranked Knowledge Chunk
                    </h3>
                    <span className="font-mono text-xs text-[#7C8CFF] font-bold">
                      Confidence Score: {formatScore(bestMatch.score)}
                    </span>
                  </div>

                  <p className="text-xs text-slate-300 font-mono bg-[#11151C] p-3 rounded-lg border border-white/[0.05] leading-relaxed">
                    "{bestMatch.text || 'No text snippet'}"
                  </p>
                </div>
              </div>
            )}

            {/* Tab 2: Rankings & RRF */}
            {activeTab === 'rankings' && (
              <div className="space-y-4">
                {/* Horizontal Peak Score Comparison */}
                <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-3">
                  <h3 className="font-semibold text-xs text-white uppercase tracking-tight flex items-center space-x-2">
                    <BarChart2 className="w-3.5 h-3.5 text-[#35C9E8]" />
                    <span>Retriever Peak Score Comparison</span>
                  </h3>

                  <div className="space-y-2 font-mono text-xs">
                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span className="text-[#35C9E8]">Dense Vector (ChromaDB MiniLM):</span>
                        <span>{topSemantic !== null ? formatScore(topSemantic) : '0.0000'}</span>
                      </div>
                      <div className="w-full bg-white/[0.05] h-1.5 rounded-full overflow-hidden">
                        <div
                          className="bg-[#35C9E8] h-full rounded-full"
                          style={{ width: `${topSemantic !== null ? formatScorePercent(topSemantic) : 0}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span className="text-[#E9B65C]">Lexical BM25 (Exact Token Frequency):</span>
                        <span>{topBm25 !== null ? formatScore(topBm25) : '0.0000'}</span>
                      </div>
                      <div className="w-full bg-white/[0.05] h-1.5 rounded-full overflow-hidden">
                        <div
                          className="bg-[#E9B65C] h-full rounded-full"
                          style={{ width: `${topBm25 !== null ? formatScorePercent(topBm25) : 0}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-slate-300 mb-1">
                        <span className="text-[#7C8CFF]">Consensus (Reciprocal Rank Fusion k=60):</span>
                        <span>{topRrf !== null ? formatScore(topRrf) : '0.0000'}</span>
                      </div>
                      <div className="w-full bg-white/[0.05] h-1.5 rounded-full overflow-hidden">
                        <div
                          className="bg-[#7C8CFF] h-full rounded-full"
                          style={{ width: `${topRrf !== null ? formatScorePercent(topRrf) : 0}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                {/* Ranked Candidates Table */}
                <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07]">
                  <h3 className="font-semibold text-xs text-white uppercase tracking-tight mb-3">
                    Final Ranked Candidates (Section-Aware Prioritized)
                  </h3>

                  {(!trace.prioritized_rankings || trace.prioritized_rankings.length === 0) ? (
                    <div className="text-center py-8 text-slate-500 font-mono text-xs">
                      No candidate chunks produced for this query.
                    </div>
                  ) : (
                    <div className="space-y-2.5">
                      {trace.prioritized_rankings.map((item, idx) => (
                        <div
                          key={idx}
                          className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05] hover:border-white/[0.1] transition space-y-1.5"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-mono font-bold text-xs text-[#7C8CFF]">
                              Rank #{item.rank}
                            </span>
                            <span className="font-mono text-[10px] text-slate-300 bg-white/[0.05] px-2 py-0.5 rounded border border-white/[0.08]">
                              Score: {formatScore(item.score)}
                            </span>
                          </div>

                          <p className="text-xs text-slate-300 font-mono italic leading-relaxed">
                            "{item.text}"
                          </p>

                          {item.metadata && (
                            <div className="flex flex-wrap gap-2 text-[10px] font-mono text-slate-400 pt-1">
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
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Tab 3: Query Resolution */}
            {activeTab === 'rewriting' && (
              <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-4">
                <div className="flex items-center justify-between border-b border-white/[0.05] pb-3">
                  <h3 className="font-semibold text-xs text-white uppercase tracking-tight flex items-center space-x-2">
                    <GitBranch className="w-3.5 h-3.5 text-[#7C8CFF]" />
                    <span>Multi-Turn Contextual Query Resolution</span>
                  </h3>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-mono font-medium border ${
                      trace.is_followup
                        ? 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30'
                        : 'bg-white/[0.05] text-slate-400 border-white/[0.08]'
                    }`}
                  >
                    {trace.is_followup ? 'Contextual Follow-Up Detected' : 'Self-Contained Query'}
                  </span>
                </div>

                <div className="space-y-3 font-mono text-xs">
                  <div>
                    <span className="text-[10px] text-slate-500 uppercase block mb-1">
                      Raw User Query
                    </span>
                    <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05] text-slate-200">
                      "{trace.original_query || 'N/A'}"
                    </div>
                  </div>

                  {trace.rewritten_query && trace.rewritten_query !== trace.original_query ? (
                    <div>
                      <span className="text-[10px] text-[#7C8CFF] uppercase block mb-1">
                        Rewritten Standalone Query for Dense & Lexical Retrievers
                      </span>
                      <div className="p-3 bg-[#7C8CFF]/10 rounded-lg border border-[#7C8CFF]/30 text-[#7C8CFF]">
                        "{trace.rewritten_query}"
                      </div>
                      <p className="text-[10px] text-slate-500 mt-1">
                        Pronouns, ordinals, and sequence references were resolved against prior conversation turns before searching ChromaDB & BM25.
                      </p>
                    </div>
                  ) : (
                    <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05] text-slate-400 text-[11px]">
                      No query rewriting was triggered. Query was evaluated as standalone.
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Tab 4: Generation */}
            {activeTab === 'generation' && (
              <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-4">
                <h3 className="font-semibold text-xs text-white uppercase tracking-tight flex items-center space-x-2">
                  <Sparkles className="w-3.5 h-3.5 text-[#7C8CFF]" />
                  <span>Local LLM Generation Telemetry</span>
                </h3>

                <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                  <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                    <span className="text-[10px] text-slate-500 uppercase block mb-1">Model</span>
                    <span className="text-white font-semibold">{generation.model || 'qwen3.5:4b'}</span>
                  </div>
                  <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                    <span className="text-[10px] text-slate-500 uppercase block mb-1">Status</span>
                    <span className="text-[#29C995] font-semibold">{generation.status || 'success'}</span>
                  </div>
                  <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                    <span className="text-[10px] text-slate-500 uppercase block mb-1">Inference Latency</span>
                    <span className="text-white font-semibold">{formatLatency(generation.latency_ms)}</span>
                  </div>
                  <div className="p-3 bg-[#11151C] rounded-lg border border-white/[0.05]">
                    <span className="text-[10px] text-slate-500 uppercase block mb-1">Finish Reason</span>
                    <span className="text-white font-semibold">{generation.finish_reason || 'stop'}</span>
                  </div>
                </div>
              </div>
            )}

            {/* Tab 5: Raw Trace JSON */}
            {activeTab === 'raw' && (
              <div className="p-5 bg-[#0D1015] rounded-xl border border-white/[0.07] space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-mono text-slate-400">Complete Backend JSON Response</span>
                  <button
                    onClick={handleCopyJson}
                    className="flex items-center space-x-1.5 px-3 py-1 rounded bg-white/[0.05] hover:bg-white/[0.1] text-slate-300 text-xs font-mono transition border border-white/[0.08] cursor-pointer"
                  >
                    {copied ? <Check className="w-3 h-3 text-[#29C995]" /> : <Copy className="w-3 h-3" />}
                    <span>{copied ? 'Copied' : 'Copy JSON'}</span>
                  </button>
                </div>

                <pre className="p-4 bg-[#08090C] rounded-xl border border-white/[0.07] text-[10px] font-mono text-[#7C8CFF] overflow-x-auto max-h-[500px] leading-relaxed">
                  {JSON.stringify(details, null, 2)}
                </pre>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
