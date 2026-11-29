import React, { useState, useEffect, useRef, useMemo } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import Lenis from 'lenis';
import { ArrowRight, AlertCircle, CheckCircle2 } from 'lucide-react';

gsap.registerPlugin(ScrollTrigger);

export function ObservabilityView({
  details,
  conversations = [],
  onSelectDetails,
  onNavigateAsk,
}) {
  const containerRef = useRef(null);
  const routeRef = useRef(null);
  const svgPathBm25Ref = useRef(null);
  const svgPathDenseRef = useRef(null);
  const packetBm25Ref = useRef(null);
  const packetDenseRef = useRef(null);

  // Extract all queries and assistant messages from conversations for aggregate statistics
  const { allTurns, aggregate } = useMemo(() => {
    const turns = [];
    let hybridCount = 0;
    let keywordCount = 0;
    let semanticCount = 0;
    let conversationalCount = 0;
    let fallbackCount = 0;
    const latencyHistory = [];

    (conversations || []).forEach((conv) => {
      const msgs = conv.messages || [];
      for (let i = 0; i < msgs.length; i++) {
        if (msgs[i].role === 'assistant') {
          const userMsg = msgs[i - 1]?.role === 'user' ? msgs[i - 1].content : conv.title;
          const decision = (msgs[i].planner_decision || 'hybrid').toLowerCase();
          const latency = msgs[i].trace?.latency_ms ?? msgs[i].generation?.latency_ms;
          const fallback = Boolean(msgs[i].used_fallback_tool);

          if (decision.includes('hybrid')) hybridCount++;
          else if (decision.includes('keyword')) keywordCount++;
          else if (decision.includes('semantic')) semanticCount++;
          else conversationalCount++;

          if (fallback) fallbackCount++;
          if (typeof latency === 'number' && latency > 0) {
            latencyHistory.push({
              query: userMsg || 'Query',
              latency,
              index: latencyHistory.length + 1,
            });
          }

          turns.push({
            userQuery: userMsg || conv.title || 'Inquiry',
            assistantMessage: msgs[i],
          });
        }
      }
    });

    const total = turns.length;
    return {
      allTurns: turns,
      aggregate: {
        totalQueries: total,
        hybridCount,
        keywordCount,
        semanticCount,
        conversationalCount,
        fallbackCount,
        fallbackRate: total > 0 ? Math.round((fallbackCount / total) * 100) : 0,
        latencyHistory,
      },
    };
  }, [conversations]);

  // Determine active query & message to trace
  const activeTurn = useMemo(() => {
    if (details) {
      // Find matching turn if possible
      const match = allTurns.find((t) => t.assistantMessage === details);
      return {
        userQuery: match?.userQuery || 'Recent inquiry',
        message: details,
      };
    }
    if (allTurns.length > 0) {
      return allTurns[allTurns.length - 1];
    }
    return null;
  }, [details, allTurns]);

  const isSimulatedEmpty = typeof window !== 'undefined' && window.location.search.includes('empty');
  const isEmpty = isSimulatedEmpty || !activeTurn;
  const message = activeTurn?.message || {};
  const trace = message.trace || {};
  const sources = message.sources || [];
  const plannerDecision = (message.planner_decision || '').toLowerCase();
  const isConversational =
    plannerDecision.includes('greeting') ||
    plannerDecision.includes('conversational');
  const isFallback = Boolean(message.used_fallback_tool);
  const latency = trace.latency_ms ?? message.generation?.latency_ms;
  const bestScore = message.best_match?.score;
  const closestLocalMatch = trace.closest_local_match || message.closest_local_match;
  const closestScore =
    typeof closestLocalMatch === 'object' && closestLocalMatch !== null
      ? closestLocalMatch.score
      : typeof closestLocalMatch === 'number'
      ? closestLocalMatch
      : null;

  // Extract top-3 lane candidates
  const topBm25Chunks = useMemo(() => {
    const scores = trace.bm25_top_k_scores || [];
    return sources.slice(0, 3).map((s, i) => ({
      filename: s.filename || 'Document',
      rank: s.bm25_rank ?? (i + 1),
      score: scores[i] !== undefined ? (typeof scores[i] === 'number' ? scores[i].toFixed(4) : scores[i]) : (s.score ? s.score.toFixed(4) : '—'),
    }));
  }, [trace, sources]);

  const topDenseChunks = useMemo(() => {
    const scores = trace.semantic_top_k_scores || [];
    return sources.slice(0, 3).map((s, i) => ({
      filename: s.filename || 'Document',
      rank: s.dense_rank ?? (i + 1),
      score: scores[i] !== undefined ? (typeof scores[i] === 'number' ? scores[i].toFixed(4) : scores[i]) : (s.score ? s.score.toFixed(4) : '—'),
    }));
  }, [trace, sources]);

  // Extract top-5 fused chunks
  const fusedChunks = useMemo(() => {
    return sources.slice(0, 5).map((s, i) => ({
      filename: s.filename || 'Document',
      page: s.page_number,
      bm25Rank: s.bm25_rank ?? (i + 1),
      denseRank: s.dense_rank ?? (i + 2),
      fusedRank: i + 1,
      score: typeof s.score === 'number' ? s.score.toFixed(4) : (s.score || '—'),
    }));
  }, [sources]);

  // Lenis smooth scroll on this page only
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

    const updateScrollTrigger = () => ScrollTrigger.update();
    lenis.on('scroll', updateScrollTrigger);

    const tickerCb = (time) => {
      lenis.raf(time * 1000);
    };
    gsap.ticker.add(tickerCb);
    gsap.ticker.lagSmoothing(0);

    return () => {
      cancelAnimationFrame(frameId);
      gsap.ticker.remove(tickerCb);
      lenis.destroy();
      ScrollTrigger.getAll().forEach((t) => t.kill());
    };
  }, []);

  // GSAP ScrollTrigger for pinned scrub on desktop
  useEffect(() => {
    const isReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const isMobile = window.innerWidth < 1024;

    if (isReduced || isMobile || isEmpty || isConversational || !routeRef.current) {
      return;
    }

    const routeEl = routeRef.current;
    const packetBm25 = packetBm25Ref.current;
    const packetDense = packetDenseRef.current;

    const ctx = gsap.context(() => {
      const tl = gsap.timeline({
        scrollTrigger: {
          trigger: routeEl,
          pin: true,
          start: 'top top+=64',
          end: '+=800',
          scrub: 0.7,
        },
      });

      // Animate packet dots travelling along SVG lanes
      if (packetBm25) {
        tl.fromTo(
          packetBm25,
          { attr: { cx: 160, cy: 110 } },
          { attr: { cx: 480, cy: 110 }, ease: 'power2.inOut' },
          0
        );
      }
      if (packetDense) {
        tl.fromTo(
          packetDense,
          { attr: { cx: 160, cy: 230 } },
          { attr: { cx: 480, cy: 230 }, ease: 'power2.inOut' },
          0
        );
      }
    }, containerRef);

    return () => {
      ctx.revert();
    };
  }, [isEmpty, isConversational]);

  // Empty state rendering
  if (isEmpty) {
    return (
      <div className="min-h-[calc(100vh-4rem)] max-w-5xl mx-auto py-16 px-6 select-none font-sans">
        <h1 className="font-display font-black text-4xl sm:text-6xl text-[#0E0E10] tracking-tight pb-8 border-b-2 border-[#0E0E10]">
          Trace
        </h1>
        <div className="py-20 text-center space-y-4">
          <p className="font-sans text-xl text-[#6B675F]">
            Ask a question and its route appears here.
          </p>
          {onNavigateAsk && (
            <button
              onClick={onNavigateAsk}
              className="inline-flex items-center space-x-2 text-base font-medium text-[#0E0E10] underline underline-offset-4 hover:text-[#FF4A1C] transition-colors cursor-pointer"
            >
              <span>Go to Ask</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div ref={containerRef} className="min-h-[calc(100vh-4rem)] max-w-6xl mx-auto py-8 px-4 sm:px-6 select-none font-sans space-y-16">
      {/* Keyboard Accessibility: Skip to charts */}
      <a
        href="#trace-charts"
        className="sr-only focus:not-sr-only focus:inline-block px-4 py-2 bg-[#0E0E10] text-[#ECE8DF] font-sans text-sm mb-4"
      >
        Skip to charts
      </a>

      {/* Page Title */}
      <div className="pb-8 border-b-2 border-[#0E0E10] flex flex-wrap items-baseline justify-between gap-4">
        <div>
          <h1 className="font-display font-black text-4xl sm:text-6xl text-[#0E0E10] tracking-tight">
            Trace
          </h1>
          <p className="font-sans text-base sm:text-lg text-[#6B675F] mt-1">
            Pipeline route execution and aggregate query analytics
          </p>
        </div>

        {/* Telemetry Readout */}
        <div className="flex items-center space-x-4 font-sans text-sm text-[#6B675F]">
          {latency && (
            <span>
              Latency: <strong className="font-mono text-[#0E0E10]">{latency}ms</strong>
            </span>
          )}
          {isFallback ? (
            <span>
              {closestScore !== null && closestScore !== undefined ? (
                <>Closest match: <strong className="font-mono text-[#0E0E10]">{typeof closestScore === 'number' ? closestScore.toFixed(2) : closestScore}</strong>, </>
              ) : null}
              Cutoff: <strong className="font-mono text-[#0E0E10]">0.40</strong>
            </span>
          ) : (
            !isConversational && bestScore !== undefined && bestScore !== null && (
              <span>
                Top score: <strong className="font-mono text-[#0E0E10]">
                  {typeof bestScore === 'number' ? bestScore.toFixed(4) : bestScore}
                </strong>
              </span>
            )
          )}
        </div>
      </div>

      {/* SECTION 1: ROUTE MAP */}
      <section ref={routeRef} className="space-y-8">
        {/* Left Headline (Question) + Right Status */}
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-6 pb-6 border-b border-[#0E0E10]/15">
          <div className="max-w-2xl">
            <span className="text-xs text-[#6B675F] block mb-2">Original inquiry</span>
            <h2 className="font-display font-bold text-2xl sm:text-4xl text-[#0E0E10] tracking-tight leading-tight select-text">
              {activeTurn.userQuery}
            </h2>
          </div>

          <div className="text-left lg:text-right font-sans text-sm space-y-1">
            <span className="text-xs text-[#6B675F] block">Classification</span>
            <span className="font-display font-bold text-xl text-[#0E0E10] block uppercase">
              {isConversational ? 'Conversational' : isFallback ? 'Fallback triggered' : (plannerDecision || 'Hybrid search')}
            </span>
          </div>
        </div>

        {/* Case A: Conversational Reply */}
        {isConversational && (
          <div className="p-8 sm:p-12 bg-[#F7F4EE] border-2 border-[#0E0E10] space-y-3">
            <h3 className="font-display font-bold text-2xl text-[#0E0E10]">
              No search was needed
            </h3>
            <p className="font-sans text-base text-[#6B675F] max-w-2xl leading-relaxed">
              This inquiry was recognized as a conversational turn and answered directly by the language model without retrieving document chunks from the archive.
            </p>
          </div>
        )}

        {/* Case B: Fallback / No Match */}
        {!isConversational && isFallback && (
          <div className="p-8 sm:p-12 bg-[#F7F4EE] border-2 border-[#FF4A1C] space-y-4">
            <div className="flex items-center space-x-2 text-[#FF4A1C]">
              <AlertCircle className="w-5 h-5" />
              <h3 className="font-display font-bold text-2xl text-[#0E0E10]">
                Nothing scored high enough, so no answer was generated
              </h3>
            </div>
            <p className="font-sans text-base text-[#6B675F] max-w-2xl leading-relaxed">
              Both retrieval lanes ended below the 0.40 consensus cutoff. Grounded inference was skipped to prevent hallucination.
            </p>
            {closestLocalMatch && (
              <div className="pt-2">
                <span className="text-xs text-[#6B675F] block mb-1">
                  Closest match ({closestScore !== null && closestScore !== undefined ? `score ${(typeof closestScore === 'number' ? closestScore.toFixed(2) : closestScore)}, ` : ''}cutoff 0.40)
                </span>
                <p className="font-sans text-sm text-[#0E0E10] font-medium bg-[#ECE8DF] p-3 border border-[#0E0E10]/15 select-text">
                  {typeof closestLocalMatch === 'object' ? closestLocalMatch.text : closestLocalMatch}
                </p>
              </div>
            )}
          </div>
        )}

        {/* Case C: Normal Retrieval Pipeline (Desktop SVG Canvas + Mobile Vertical Stack) */}
        {!isConversational && !isFallback && (
          <div className="space-y-6">
            {/* Desktop SVG Pipeline */}
            <div className="hidden lg:block relative p-8 bg-[#F7F4EE] border-2 border-[#0E0E10]">
              <svg viewBox="0 0 640 340" className="w-full h-auto overflow-visible" aria-label="Dual-lane retrieval pipeline">
                {/* Paths */}
                {/* Query to Router */}
                <line x1="40" y1="170" x2="140" y2="170" stroke="#0E0E10" strokeWidth="2.5" />

                {/* Router to BM25 Lane (Orange) */}
                <path
                  ref={svgPathBm25Ref}
                  d="M 140 170 C 180 170, 180 110, 240 110 L 440 110"
                  fill="none"
                  stroke="#FF4A1C"
                  strokeWidth="2.5"
                />

                {/* Router to Dense Lane (Cobalt) */}
                <path
                  ref={svgPathDenseRef}
                  d="M 140 170 C 180 170, 180 230, 240 230 L 440 230"
                  fill="none"
                  stroke="#2A3BFF"
                  strokeWidth="2.5"
                />

                {/* BM25 & Dense to RRF Node (Ink) */}
                <path d="M 440 110 C 480 110, 480 170, 520 170" fill="none" stroke="#0E0E10" strokeWidth="2.5" />
                <path d="M 440 230 C 480 230, 480 170, 520 170" fill="none" stroke="#0E0E10" strokeWidth="2.5" />

                {/* RRF Node to Answer */}
                <line x1="520" y1="170" x2="600" y2="170" stroke="#0E0E10" strokeWidth="2.5" />

                {/* Scroll-Scrubbed Moving Packets */}
                <circle ref={packetBm25Ref} cx="240" cy="110" r="5" fill="#FF4A1C" stroke="#0E0E10" strokeWidth="1.5" />
                <circle ref={packetDenseRef} cx="240" cy="230" r="5" fill="#2A3BFF" stroke="#0E0E10" strokeWidth="1.5" />

                {/* Nodes */}
                {/* Query Node */}
                <circle cx="40" cy="170" r="14" fill="#ECE8DF" stroke="#0E0E10" strokeWidth="2" />
                <text x="40" y="205" textAnchor="middle" className="font-sans text-[13px] fill-[#0E0E10]">Query</text>

                {/* Router Node */}
                <circle cx="140" cy="170" r="14" fill="#0E0E10" stroke="#0E0E10" strokeWidth="2" />
                <text x="140" y="205" textAnchor="middle" className="font-sans text-[13px] fill-[#0E0E10]">Router</text>

                {/* BM25 Lane Label */}
                <rect x="250" y="85" width="160" height="26" fill="#FF4A1C" />
                <text x="330" y="103" textAnchor="middle" className="font-sans text-[13px] font-bold fill-[#0E0E10]">
                  BM25 Lane (Lexical)
                </text>

                {/* Dense Lane Label */}
                <rect x="250" y="220" width="160" height="26" fill="#2A3BFF" />
                <text x="330" y="238" textAnchor="middle" className="font-sans text-[13px] font-bold fill-[#FFFFFF]">
                  Dense Lane (MiniLM)
                </text>

                {/* RRF Node */}
                <circle cx="520" cy="170" r="16" fill="#0E0E10" stroke="#0E0E10" strokeWidth="2" />
                <text x="520" y="165" textAnchor="middle" className="font-sans text-[10px] font-bold fill-[#ECE8DF]">RRF</text>
                <text x="520" y="177" textAnchor="middle" className="font-mono text-[9px] fill-[#ECE8DF]">k=60</text>
                <text x="520" y="205" textAnchor="middle" className="font-sans text-[13px] fill-[#0E0E10]">Fusion</text>

                {/* Answer Node */}
                <circle cx="600" cy="170" r="14" fill="#ECE8DF" stroke="#0E0E10" strokeWidth="2" />
                <text x="600" y="205" textAnchor="middle" className="font-sans text-[13px] fill-[#0E0E10]">Answer</text>
              </svg>
            </div>

            {/* Lane Candidate Breakdown (Carries top 3 chunks) */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* BM25 Lane Top 3 */}
              <div className="p-6 bg-[#F7F4EE] border-2 border-[#FF4A1C] space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-[#0E0E10]/10">
                  <span className="font-sans font-bold text-base text-[#0E0E10]">
                    BM25 sparse lane
                  </span>
                  <span className="px-2 py-0.5 bg-[#FF4A1C] text-[#0E0E10] font-sans text-xs font-bold">
                    Orange lane
                  </span>
                </div>
                <div className="space-y-2">
                  {topBm25Chunks.map((c, i) => (
                    <div key={i} className="flex items-center justify-between text-sm py-1 border-b border-[#0E0E10]/5">
                      <span className="truncate max-w-[200px] text-[#0E0E10] font-medium">{c.filename}</span>
                      <div className="flex items-center space-x-3 text-xs">
                        <span className="font-mono text-[#FF4A1C] font-bold">Rank #{c.rank}</span>
                        <span className="font-mono text-[#6B675F]">{c.score}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Dense Lane Top 3 */}
              <div className="p-6 bg-[#F7F4EE] border-2 border-[#2A3BFF] space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-[#0E0E10]/10">
                  <span className="font-sans font-bold text-base text-[#0E0E10]">
                    Dense embedding lane
                  </span>
                  <span className="px-2 py-0.5 bg-[#2A3BFF] text-white font-sans text-xs font-bold">
                    Cobalt lane
                  </span>
                </div>
                <div className="space-y-2">
                  {topDenseChunks.map((c, i) => (
                    <div key={i} className="flex items-center justify-between text-sm py-1 border-b border-[#0E0E10]/5">
                      <span className="truncate max-w-[200px] text-[#0E0E10] font-medium">{c.filename}</span>
                      <div className="flex items-center space-x-3 text-xs">
                        <span className="font-mono text-[#2A3BFF] font-bold">Rank #{c.rank}</span>
                        <span className="font-mono text-[#6B675F]">{c.score}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* RRF Consensus Ordering (Top 5 Chunks Rank Comparison) */}
            <div className="p-6 sm:p-8 bg-[#F7F4EE] border-2 border-[#0E0E10] space-y-4">
              <div>
                <h3 className="font-display font-bold text-xl text-[#0E0E10]">
                  Consensus fusion order (RRF, k=60)
                </h3>
                <p className="font-sans text-sm text-[#6B675F] mt-0.5">
                  Comparison showing how lexical and dense rankings were reconciled into final presentation order.
                </p>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left font-sans text-sm">
                  <thead>
                    <tr className="border-b-2 border-[#0E0E10] text-[#6B675F]">
                      <th className="py-2.5 font-normal">Candidate document</th>
                      <th className="py-2.5 font-normal">BM25 rank</th>
                      <th className="py-2.5 font-normal">Dense rank</th>
                      <th className="py-2.5 font-normal">Fused rank</th>
                      <th className="py-2.5 font-normal text-right">RRF score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y border-b border-[#0E0E10]/15">
                    {fusedChunks.map((chunk, idx) => (
                      <tr key={idx} className="hover:bg-[#ECE8DF]/60 transition-colors">
                        <td className="py-3 font-medium text-[#0E0E10]">
                          {chunk.filename}
                          {chunk.page && <span className="text-xs text-[#6B675F] ml-2 font-mono">p. {chunk.page}</span>}
                        </td>
                        <td className="py-3">
                          <span className="font-mono text-xs font-bold px-2 py-0.5 bg-[#FF4A1C] text-[#0E0E10]">
                            #{chunk.bm25Rank}
                          </span>
                        </td>
                        <td className="py-3">
                          <span className="font-mono text-xs font-bold px-2 py-0.5 bg-[#2A3BFF] text-white">
                            #{chunk.denseRank}
                          </span>
                        </td>
                        <td className="py-3 font-mono font-bold text-[#0E0E10]">
                          #{chunk.fusedRank}
                        </td>
                        <td className="py-3 text-right font-mono font-bold text-[#0E0E10]">
                          {chunk.score}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* SECTION 2: ACROSS ALL QUESTIONS */}
      <section id="trace-charts" className="space-y-8 pt-8 border-t-2 border-[#0E0E10]">
        <div>
          <h2 className="font-display font-black text-3xl sm:text-5xl text-[#0E0E10] tracking-tight">
            Across all questions
          </h2>
          <p className="font-sans text-base text-[#6B675F] mt-1">
            Aggregate retrieval patterns across {aggregate.totalQueries} stored inquiries.
          </p>
        </div>

        {/* Fallback Rate: One Big Number with Fraction */}
        <div className="p-8 bg-[#F7F4EE] border-2 border-[#0E0E10] flex flex-col sm:flex-row sm:items-baseline justify-between gap-4">
          <div>
            <span className="font-sans text-sm text-[#6B675F] block mb-1">Overall fallback rate</span>
            <div className="flex items-baseline space-x-3">
              <span className="font-mono font-black text-5xl sm:text-7xl text-[#0E0E10]">
                {aggregate.fallbackRate}%
              </span>
              <span className="font-sans text-base text-[#6B675F]">
                ({aggregate.fallbackCount} of {aggregate.totalQueries} {aggregate.totalQueries === 1 ? 'question' : 'questions'} triggered fallback)
              </span>
            </div>
          </div>

          <div className="font-sans text-sm text-[#6B675F] max-w-sm">
            Questions triggering fallback scored below the 0.40 cutoff, protecting against ungrounded speculation.
          </div>
        </div>

        {/* Chart 1: Latency Over Time (Hand-Built SVG Line Chart) */}
        <div className="p-8 bg-[#F7F4EE] border-2 border-[#0E0E10] space-y-4">
          <div>
            <h3 className="font-display font-bold text-xl text-[#0E0E10]">
              Latency over time
            </h3>
            <p className="font-sans text-sm text-[#6B675F]">
              Response duration in milliseconds across consecutive queries.
            </p>
          </div>

          {aggregate.latencyHistory.length < 1 ? (
            <div className="py-12 text-center font-sans text-sm text-[#6B675F]">
              No latency points recorded yet.
            </div>
          ) : (
            <div className="pt-4 overflow-x-auto">
              <svg viewBox="0 0 680 200" className="w-full min-w-[500px] h-auto overflow-visible" aria-label="Latency line chart">
                {/* Horizontal Guide Lines */}
                <line x1="40" y1="30" x2="640" y2="30" stroke="#0E0E10" strokeOpacity="0.1" />
                <line x1="40" y1="85" x2="640" y2="85" stroke="#0E0E10" strokeOpacity="0.1" />
                <line x1="40" y1="140" x2="640" y2="140" stroke="#0E0E10" strokeOpacity="0.1" />
                <line x1="40" y1="170" x2="640" y2="170" stroke="#0E0E10" strokeWidth="1.5" />

                {/* Y Axis Labels (13px Instrument Sans) */}
                <text x="32" y="34" textAnchor="end" className="font-sans text-[13px] fill-[#6B675F]">150ms</text>
                <text x="32" y="89" textAnchor="end" className="font-sans text-[13px] fill-[#6B675F]">100ms</text>
                <text x="32" y="144" textAnchor="end" className="font-sans text-[13px] fill-[#6B675F]">50ms</text>
                <text x="32" y="174" textAnchor="end" className="font-sans text-[13px] fill-[#6B675F]">0ms</text>

                {/* SVG Path Calculation */}
                {(() => {
                  const pts = aggregate.latencyHistory;
                  const maxLat = Math.max(160, ...pts.map((p) => p.latency));
                  const stepX = pts.length > 1 ? 580 / (pts.length - 1) : 0;

                  const pointsString = pts
                    .map((p, idx) => {
                      const cx = 50 + (pts.length === 1 ? 290 : idx * stepX);
                      const cy = 170 - (p.latency / maxLat) * 135;
                      return `${cx},${cy}`;
                    })
                    .join(' ');

                  return (
                    <>
                      {pts.length > 1 && (
                        <polyline
                          fill="none"
                          stroke="#0E0E10"
                          strokeWidth="2.5"
                          points={pointsString}
                        />
                      )}
                      {pts.map((p, idx) => {
                        const cx = 50 + (pts.length === 1 ? 290 : idx * stepX);
                        const cy = 170 - (p.latency / maxLat) * 135;
                        return (
                          <g key={idx}>
                            <circle cx={cx} cy={cy} r="4.5" fill="#FF4A1C" stroke="#0E0E10" strokeWidth="2" />
                            {/* Direct label on mark */}
                            <text
                              x={cx}
                              y={cy - 10}
                              textAnchor="middle"
                              className="font-mono text-xs font-bold fill-[#0E0E10]"
                            >
                              {p.latency}ms
                            </text>
                            <text
                              x={cx}
                              y="190"
                              textAnchor="middle"
                              className="font-sans text-[13px] fill-[#6B675F]"
                            >
                              #{idx + 1}
                            </text>
                          </g>
                        );
                      })}
                    </>
                  );
                })()}
              </svg>
            </div>
          )}
        </div>

        {/* Chart 2: How Questions Were Routed (Horizontal SVG Bars with Direct Labels) */}
        <div className="p-8 bg-[#F7F4EE] border-2 border-[#0E0E10] space-y-6">
          <div>
            <h3 className="font-display font-bold text-xl text-[#0E0E10]">
              How questions were routed
            </h3>
            <p className="font-sans text-sm text-[#6B675F]">
              Distribution of planner decisions across lexical, dense, hybrid, and conversational paths.
            </p>
          </div>

          <div className="space-y-4">
            {[
              {
                label: 'Hybrid search',
                count: aggregate.hybridCount,
                color: '#0E0E10',
                textColor: '#0E0E10',
              },
              {
                label: 'Dense semantic search',
                count: aggregate.semanticCount,
                color: '#2A3BFF',
                textColor: '#2A3BFF',
              },
              {
                label: 'Keyword search (BM25)',
                count: aggregate.keywordCount,
                color: '#FF4A1C',
                textColor: '#FF4A1C',
              },
              {
                label: 'Conversational (no search)',
                count: aggregate.conversationalCount,
                color: '#6B675F',
                textColor: '#6B675F',
              },
            ].map((route, idx) => {
              const pct = aggregate.totalQueries > 0 ? Math.round((route.count / aggregate.totalQueries) * 100) : 0;
              return (
                <div key={idx} className="space-y-1.5">
                  <div className="flex items-center justify-between font-sans text-[13px]">
                    <span className="font-medium text-[#0E0E10]">{route.label}</span>
                    <span className="text-[#6B675F]">
                      <strong className="font-mono text-[#0E0E10]">{route.count}</strong> {route.count === 1 ? 'question' : 'questions'} (<strong className="font-mono">{pct}%</strong>)
                    </span>
                  </div>
                  <div className="w-full bg-[#ECE8DF] h-3 overflow-hidden">
                    <div
                      className="h-full transition-all duration-300"
                      style={{
                        width: `${Math.max(pct > 0 ? 4 : 0, pct)}%`,
                        backgroundColor: route.color,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
