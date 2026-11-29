import React, { useState, useEffect } from 'react';
import {
  Settings,
  Server,
  Cpu,
  Database,
  Trash2,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Shield,
  Layers,
  Terminal,
  Activity,
  Network,
  Lock,
  GitBranch,
  Sparkles,
} from 'lucide-react';
import { checkHealth } from '../services/api';

export function SettingsView({ onClearConversations, conversationCount }) {
  const [health, setHealth] = useState({ loading: false, data: null, error: null, latencyMs: null });
  const [clearedNotice, setClearedNotice] = useState(false);

  const fetchHealth = async () => {
    setHealth((prev) => ({ ...prev, loading: true }));
    const start = performance.now();
    try {
      const data = await checkHealth();
      const latencyMs = Math.round(performance.now() - start);
      setHealth({ loading: false, data, error: null, latencyMs });
    } catch (err) {
      setHealth({ loading: false, data: null, error: err.message, latencyMs: null });
    }
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const handleClear = () => {
    if (window.confirm('Are you sure you want to delete all saved conversations from local storage?')) {
      onClearConversations();
      setClearedNotice(true);
      setTimeout(() => setClearedNotice(false), 3000);
    }
  };

  return (
    <div className="flex-1 flex flex-col h-full bg-[#08090C] bg-grid-technical overflow-y-auto select-none">
      <div className="p-6 md:p-8 max-w-5xl mx-auto w-full space-y-6">
        {/* Page Hero Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-white/[0.06]">
          <div>
            <div className="inline-flex items-center space-x-2 px-2.5 py-0.5 rounded-full bg-white/[0.04] border border-white/[0.08] text-[10px] font-mono text-[#7C8CFF] mb-1.5">
              <Settings className="w-3 h-3 text-[#7C8CFF]" />
              <span>System Configuration & Health</span>
            </div>
            <h2 className="text-xl font-bold text-white tracking-tight">
              System Architecture & Agent Specs
            </h2>
            <p className="text-xs text-slate-400 font-mono mt-0.5">
              FastAPI service status, local LLM runtime, vector store settings, and session memory.
            </p>
          </div>

          <div className="flex items-center space-x-2 font-mono text-xs">
            <span className="px-3 py-1 rounded-lg bg-[#0D1015] border border-white/[0.07] text-slate-300 flex items-center space-x-2 shadow-subtle">
              <span
                className={`w-2 h-2 rounded-full ${
                  health.data?.status === 'ok'
                    ? 'bg-[#29C995] shadow-[0_0_6px_#29C995]'
                    : health.loading
                    ? 'bg-[#E9B65C] animate-pulse'
                    : 'bg-[#F07178]'
                }`}
              />
              <span>{health.data?.status === 'ok' ? 'All Systems Operational' : 'Checking Connection...'}</span>
            </span>
          </div>
        </div>

        {/* Live Backend Health Monitor */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-6 shadow-elevated">
          <div className="flex items-center justify-between mb-4 border-b border-white/[0.05] pb-3">
            <div className="flex items-center space-x-3">
              <div className="w-8 h-8 rounded-lg bg-[#29C995]/10 border border-[#29C995]/20 text-[#29C995] flex items-center justify-center">
                <Server className="w-4 h-4" />
              </div>
              <div>
                <h3 className="font-semibold text-xs text-white uppercase tracking-tight">
                  FastAPI Backend Service Status
                </h3>
                <p className="text-[11px] text-slate-400 font-mono">Live health check at GET /health</p>
              </div>
            </div>

            <button
              onClick={fetchHealth}
              disabled={health.loading}
              className="flex items-center space-x-1.5 px-3 py-1.5 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] text-slate-200 text-xs font-medium border border-white/[0.08] transition cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${health.loading ? 'animate-spin text-[#7C8CFF]' : ''}`} />
              <span>Ping Backend</span>
            </button>
          </div>

          {health.loading && (
            <div className="p-4 rounded-xl bg-[#08090C] border border-white/[0.05] text-xs text-slate-400 font-mono flex items-center space-x-2">
              <RefreshCw className="w-3.5 h-3.5 animate-spin text-[#7C8CFF]" />
              <span>Pinging backend at 127.0.0.1:8000/health...</span>
            </div>
          )}

          {health.data && (
            <div className="p-4 rounded-xl bg-[#29C995]/5 border border-[#29C995]/20 text-[#29C995] text-xs space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center space-x-2 font-semibold text-white">
                  <CheckCircle2 className="w-4 h-4 text-[#29C995]" />
                  <span>Service Online & Responding</span>
                </div>
                <span className="font-mono text-[10px] text-[#29C995] bg-[#29C995]/10 px-2.5 py-0.5 rounded-full border border-[#29C995]/30">
                  Latency: {health.latencyMs}ms
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-white/[0.05] font-mono text-[11px]">
                <div className="p-2.5 rounded-lg bg-[#08090C] border border-white/[0.04]">
                  <span className="text-slate-500 block text-[9px] uppercase tracking-wider mb-0.5">Service</span>
                  <span className="text-white font-semibold">{health.data.service}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-[#08090C] border border-white/[0.04]">
                  <span className="text-slate-500 block text-[9px] uppercase tracking-wider mb-0.5">Status</span>
                  <span className="text-[#29C995] font-bold uppercase">{health.data.status}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-[#08090C] border border-white/[0.04]">
                  <span className="text-slate-500 block text-[9px] uppercase tracking-wider mb-0.5">Environment</span>
                  <span className="text-white">{health.data.environment}</span>
                </div>
                <div className="p-2.5 rounded-lg bg-[#08090C] border border-white/[0.04]">
                  <span className="text-slate-500 block text-[9px] uppercase tracking-wider mb-0.5">Address</span>
                  <span className="text-[#7C8CFF]">127.0.0.1:8000</span>
                </div>
              </div>
            </div>
          )}

          {health.error && (
            <div className="p-4 rounded-xl bg-[#F07178]/10 border border-[#F07178]/30 text-[#F07178] text-xs space-y-1.5">
              <div className="flex items-center space-x-2 font-semibold">
                <AlertCircle className="w-4 h-4 text-[#F07178]" />
                <span>Backend Connection Unavailable</span>
              </div>
              <p className="text-[11px] font-mono text-slate-300">{health.error}</p>
              <p className="text-[10px] font-mono text-slate-400 pt-1">
                Start the backend server: <code className="text-[#7C8CFF]">d:\old\extension\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000</code>
              </p>
            </div>
          )}
        </div>

        {/* Architecture Specifications Grid */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-6 shadow-elevated space-y-4">
          <div className="flex items-center space-x-2 border-b border-white/[0.05] pb-3">
            <Layers className="w-4 h-4 text-[#7C8CFF]" />
            <h3 className="font-semibold text-xs text-white uppercase tracking-tight">
              Reasoning Engine Runtime Configuration
            </h3>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {/* LLM Card */}
            <div className="p-4 rounded-xl bg-[#08090C] border border-white/[0.06] space-y-1.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono text-[#7C8CFF] uppercase font-semibold">
                  Local LLM Runtime
                </span>
                <span className="font-mono text-[9px] text-slate-500">Ollama API</span>
              </div>
              <div className="font-semibold text-white">Qwen 3.5 (4B Parameters)</div>
              <p className="text-[10px] text-slate-400 font-mono leading-relaxed">
                temperature=0.2 • num_predict=300 • think=false • Async HTTP inference
              </p>
            </div>

            {/* Dense Vector Card */}
            <div className="p-4 rounded-xl bg-[#08090C] border border-white/[0.06] space-y-1.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono text-[#35C9E8] uppercase font-semibold">
                  Dense Vector Embedding
                </span>
                <span className="font-mono text-[9px] text-slate-500">ChromaDB</span>
              </div>
              <div className="font-semibold text-white">all-MiniLM-L6-v2 (384-d)</div>
              <p className="text-[10px] text-slate-400 font-mono leading-relaxed">
                Cosine distance • Persistent on-disk vector store with section metadata
              </p>
            </div>

            {/* Lexical Search Card */}
            <div className="p-4 rounded-xl bg-[#08090C] border border-white/[0.06] space-y-1.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono text-[#E9B65C] uppercase font-semibold">
                  Lexical Keyword Search
                </span>
                <span className="font-mono text-[9px] text-slate-500">Rank-BM25</span>
              </div>
              <div className="font-semibold text-white">Dynamic BM25Okapi Engine</div>
              <p className="text-[10px] text-slate-400 font-mono leading-relaxed">
                Token-level structure-aware indexing synchronized with vector chunking
              </p>
            </div>

            {/* Fusion Consensus Card */}
            <div className="p-4 rounded-xl bg-[#08090C] border border-white/[0.06] space-y-1.5">
              <div className="flex items-center justify-between mb-1">
                <span className="text-[10px] font-mono text-[#29C995] uppercase font-semibold">
                  Consensus Ranking
                </span>
                <span className="font-mono text-[9px] text-slate-500">Fusion k=60</span>
              </div>
              <div className="font-semibold text-white">Reciprocal Rank Fusion (RRF)</div>
              <p className="text-[10px] text-slate-400 font-mono leading-relaxed">
                Section-aware candidate prioritization & threshold-based tool fallback
              </p>
            </div>
          </div>
        </div>

        {/* Local Storage Conversation Session Manager */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-6 shadow-elevated">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
            <div>
              <h3 className="font-semibold text-xs text-white uppercase tracking-tight">
                Conversation Session Memory
              </h3>
              <p className="text-[11px] text-slate-400 font-mono mt-0.5">
                Holding {conversationCount} conversation thread(s) in browser localStorage.
              </p>
            </div>

            <button
              onClick={handleClear}
              disabled={conversationCount === 0}
              className="flex items-center justify-center space-x-1.5 px-4 py-2 rounded-xl bg-[#F07178]/10 hover:bg-[#F07178]/20 text-[#F07178] border border-[#F07178]/30 text-xs font-semibold transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Purge All Threads</span>
            </button>
          </div>

          {clearedNotice && (
            <div className="mt-3 p-3 rounded-xl bg-[#29C995]/10 border border-[#29C995]/30 text-[#29C995] text-xs font-mono">
              All saved conversation sessions have been purged.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
