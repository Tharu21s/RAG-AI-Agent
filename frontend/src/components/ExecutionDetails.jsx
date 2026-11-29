import React, { useState } from 'react';
import { X, Copy, Check } from 'lucide-react';

export function ExecutionDetails({ details, isOpen, onClose }) {
  const [activeTab, setActiveTab] = useState('overview');
  const [copied, setCopied] = useState(false);

  if (!isOpen || !details) return null;

  const trace = details.trace || {};
  const generation = details.generation || {};
  const bestMatch = details.best_match || {};
  const sources = details.sources || [];
  const plannerDecision = (details.planner_decision || 'Hybrid').toUpperCase();
  const latency = trace.latency_ms ?? generation.latency_ms;

  const handleCopyJson = () => {
    navigator.clipboard.writeText(JSON.stringify(details, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <aside className="fixed top-16 right-0 bottom-0 w-[420px] bg-[#F7F4EE] border-l-2 border-[#0E0E10] flex flex-col z-30 select-none shadow-2xl">
      {/* Header */}
      <div className="p-4 border-b-2 border-[#0E0E10] flex items-center justify-between bg-[#ECE8DF]">
        <div className="flex items-center space-x-2">
          <span className="w-2.5 h-2.5 rounded-full bg-[#FF4A1C]" />
          <h2 className="font-display font-bold text-lg text-[#0E0E10]">
            Execution telemetry
          </h2>
        </div>

        <button
          onClick={onClose}
          className="p-1 text-[#6B675F] hover:text-[#0E0E10] cursor-pointer"
          aria-label="Close telemetry drawer"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-[#0E0E10]/15 font-sans text-sm">
        <button
          onClick={() => setActiveTab('overview')}
          className={`flex-1 py-2.5 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'overview'
              ? 'border-[#0E0E10] text-[#0E0E10] bg-[#F7F4EE]'
              : 'border-transparent text-[#6B675F] hover:text-[#0E0E10]'
          }`}
        >
          Overview
        </button>
        <button
          onClick={() => setActiveTab('rankings')}
          className={`flex-1 py-2.5 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'rankings'
              ? 'border-[#0E0E10] text-[#0E0E10] bg-[#F7F4EE]'
              : 'border-transparent text-[#6B675F] hover:text-[#0E0E10]'
          }`}
        >
          Rankings ({trace.prioritized_rankings?.length || sources.length})
        </button>
        <button
          onClick={() => setActiveTab('raw')}
          className={`flex-1 py-2.5 text-center font-medium border-b-2 transition cursor-pointer ${
            activeTab === 'raw'
              ? 'border-[#0E0E10] text-[#0E0E10] bg-[#F7F4EE]'
              : 'border-transparent text-[#6B675F] hover:text-[#0E0E10]'
          }`}
        >
          JSON
        </button>
      </div>

      {/* Content Area */}
      <div className="flex-1 overflow-y-auto p-5 space-y-5 font-sans text-sm text-[#0E0E10]">
        {activeTab === 'overview' && (
          <div className="space-y-4">
            <div className="p-4 bg-[#ECE8DF] border border-[#0E0E10]/15 space-y-1">
              <span className="text-xs text-[#6B675F] block">Router decision</span>
              <span className="font-bold text-base text-[#0E0E10] block">{plannerDecision}</span>
              <p className="text-xs text-[#6B675F]">
                Dual-lane BM25 lexical and dense vector consensus
              </p>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="p-3 bg-[#ECE8DF] border border-[#0E0E10]/15">
                <span className="text-xs text-[#6B675F] block">Total latency</span>
                <span className="font-mono font-bold text-lg text-[#0E0E10]">
                  {latency ? `${latency}ms` : '—'}
                </span>
              </div>

              <div className="p-3 bg-[#ECE8DF] border border-[#0E0E10]/15">
                <span className="text-xs text-[#6B675F] block">Best match score</span>
                <span className="font-mono font-bold text-lg text-[#0E0E10]">
                  {bestMatch.score !== undefined
                    ? typeof bestMatch.score === 'number'
                      ? bestMatch.score.toFixed(4)
                      : bestMatch.score
                    : '—'}
                </span>
              </div>
            </div>

            <div className="p-4 bg-[#ECE8DF] border border-[#0E0E10]/15 space-y-2">
              <span className="text-xs text-[#6B675F] block">Retrieved sources</span>
              <span className="font-medium text-base text-[#0E0E10] block">
                {sources.length} document chunk(s) cited
              </span>
              <div className="space-y-1 pt-1">
                {sources.map((s, idx) => (
                  <div key={idx} className="text-xs flex items-center justify-between text-[#6B675F]">
                    <span className="truncate max-w-[220px] text-[#0E0E10]">{s.filename}</span>
                    <span className="font-mono">RRF: {typeof s.score === 'number' ? s.score.toFixed(4) : s.score}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {activeTab === 'rankings' && (
          <div className="space-y-3">
            {(trace.prioritized_rankings || sources).map((r, idx) => (
              <div key={idx} className="p-3 bg-[#ECE8DF] border border-[#0E0E10]/15 space-y-1">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[#0E0E10] truncate max-w-[200px]">
                    {r.filename || 'Source'}
                  </span>
                  <span className="font-mono font-bold text-xs text-[#0E0E10]">
                    #{idx + 1}
                  </span>
                </div>
                <div className="flex items-center justify-between text-xs text-[#6B675F]">
                  <span>Chunk: <strong className="font-mono">{r.chunk_index ?? idx}</strong></span>
                  <span>Score: <strong className="font-mono">{typeof r.score === 'number' ? r.score.toFixed(4) : (r.score || '—')}</strong></span>
                </div>
              </div>
            ))}
          </div>
        )}

        {activeTab === 'raw' && (
          <div className="space-y-2">
            <div className="flex justify-end">
              <button
                onClick={handleCopyJson}
                className="inline-flex items-center space-x-1 text-xs text-[#6B675F] hover:text-[#0E0E10] underline underline-offset-4 cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-[#2A3BFF]" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy JSON'}</span>
              </button>
            </div>
            <pre className="p-3 bg-[#ECE8DF] border border-[#0E0E10]/15 font-mono text-xs text-[#0E0E10] overflow-x-auto max-h-[60vh] select-text">
              {JSON.stringify(details, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </aside>
  );
}
