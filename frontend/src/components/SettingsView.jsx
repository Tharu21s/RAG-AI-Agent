import React, { useState, useEffect } from 'react';
import Lenis from 'lenis';
import { checkHealth } from '../services/api';

export function SettingsView({ onClearConversations, conversationCount = 0 }) {
  const [health, setHealth] = useState({ loading: false, ok: false, latencyMs: null });
  const [confirmClear, setConfirmClear] = useState(false);
  const [clearedNotice, setClearedNotice] = useState(false);

  // Lenis smooth scroll on /about
  useEffect(() => {
    const isReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (isReduced) return;

    const lenis = new Lenis({
      duration: 0.8,
      easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
      orientation: 'vertical',
      smoothWheel: true,
    });

    let frameId;
    function raf(time) {
      lenis.raf(time);
      frameId = requestAnimationFrame(raf);
    }
    frameId = requestAnimationFrame(raf);

    return () => {
      cancelAnimationFrame(frameId);
      lenis.destroy();
    };
  }, []);

  const fetchHealth = async () => {
    setHealth((prev) => ({ ...prev, loading: true }));
    const start = performance.now();
    try {
      const data = await checkHealth();
      const latencyMs = Math.round(performance.now() - start);
      setHealth({ loading: false, ok: data.status === 'ok', latencyMs });
    } catch {
      setHealth({ loading: false, ok: false, latencyMs: null });
    }
  };

  useEffect(() => {
    fetchHealth();
  }, []);

  const handleClear = () => {
    onClearConversations();
    setConfirmClear(false);
    setClearedNotice(true);
    setTimeout(() => setClearedNotice(false), 3000);
  };

  const specs = [
    {
      title: 'Qwen 3.5 4B on Ollama',
      description: 'Runs entirely on local hardware with zero external cloud dependencies or third-party telemetry.',
      highlight: null,
    },
    {
      title: 'MiniLM-L6 embeddings (384-d) in ChromaDB',
      description: 'Dense vector representations mapped to persistent ChromaDB collection for semantic similarity matching.',
      highlight: 'cobalt', // Dense lane color
    },
    {
      title: 'BM25 keyword index',
      description: 'Sparse lexical matching scoring term frequency and inverse document frequency across exact document tokens.',
      highlight: 'orange', // BM25 lane color
    },
    {
      title: 'RRF fusion with k=60',
      description: 'Combines sparse and dense candidate ranks using reciprocal rank fusion with a consensus constant of 60.',
      highlight: null,
    },
    {
      title: 'Relevance cutoff 0.40',
      description: 'Filters out document chunks scoring below the 0.40 threshold to guarantee grounded answers and prevent hallucination.',
      highlight: null,
    },
  ];

  return (
    <div className="min-h-[calc(100vh-4rem)] max-w-5xl mx-auto py-8 px-4 sm:px-6 select-none">
      {/* Title "How it works" in display type */}
      <div className="pb-8 border-b-2 border-[#0E0E10]">
        <h1 className="font-display font-black text-4xl sm:text-6xl text-[#0E0E10] tracking-tight">
          How it works
        </h1>
      </div>

      {/* Big list of rows: one line of display type + one sentence */}
      <div className="divide-y-2 divide-[#0E0E10] border-b-2 border-[#0E0E10]">
        {specs.map((item, idx) => {
          const isOrange = item.highlight === 'orange';
          const isCobalt = item.highlight === 'cobalt';

          return (
            <div key={idx} className="py-8 sm:py-10 space-y-2">
              <h2
                className={`font-display font-bold text-2xl sm:text-4xl tracking-tight leading-snug ${
                  isOrange
                    ? 'text-[#FF4A1C]'
                    : isCobalt
                    ? 'text-[#2A3BFF]'
                    : 'text-[#0E0E10]'
                }`}
              >
                {item.title}
              </h2>
              <p className="font-sans text-base sm:text-lg text-[#6B675F] max-w-3xl leading-relaxed">
                {item.description}
              </p>
            </div>
          );
        })}
      </div>

      {/* System Status & Management Footer */}
      <div className="mt-12 pt-8 flex flex-col md:flex-row md:items-center justify-between gap-6 font-sans text-sm text-[#0E0E10]">
        {/* Live backend health line with latency in mono */}
        <div className="flex items-center space-x-3">
          <span
            className={`w-2.5 h-2.5 rounded-full ${
              health.ok ? 'bg-[#2A3BFF]' : 'bg-[#FF4A1C]'
            }`}
          />
          <span>
            Backend status:{' '}
            <strong>{health.ok ? 'Online' : 'Disconnected'}</strong>
            {health.latencyMs !== null && (
              <span className="text-[#6B675F]">
                {' '}(<strong className="font-mono text-[#0E0E10]">{health.latencyMs}ms</strong> latency)
              </span>
            )}
          </span>
          <span className="text-[#6B675F]">•</span>
          <button
            onClick={fetchHealth}
            disabled={health.loading}
            className="underline underline-offset-4 hover:text-[#FF4A1C] cursor-pointer transition-colors"
          >
            {health.loading ? 'Pinging...' : 'Ping again'}
          </button>
        </div>

        {/* Clear all conversations plain text button with confirm */}
        <div className="flex items-center space-x-3">
          {clearedNotice && (
            <span className="text-[#2A3BFF] font-medium">All threads cleared.</span>
          )}

          {confirmClear ? (
            <div className="flex items-center space-x-3">
              <span className="text-[#FF4A1C] font-medium">Clear all {conversationCount} conversations?</span>
              <button
                onClick={handleClear}
                className="text-[#FF4A1C] font-bold underline underline-offset-4 cursor-pointer"
              >
                Yes, clear all
              </button>
              <button
                onClick={() => setConfirmClear(false)}
                className="underline underline-offset-4 cursor-pointer opacity-80"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              onClick={() => setConfirmClear(true)}
              disabled={conversationCount === 0}
              className="text-[#6B675F] hover:text-[#FF4A1C] underline underline-offset-4 cursor-pointer transition-colors disabled:opacity-40"
            >
              Clear all conversations ({conversationCount})
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
