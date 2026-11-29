import React, { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import { ArrowRight, Check } from 'lucide-react';
import { ChunkTicket } from './ChunkTicket';

export function SignalAnswerView({
  conversation,
  onSendMessage,
  onNavigateTrace,
  isSearching = false,
}) {
  const [followUp, setFollowUp] = useState('');
  const [copiedIndex, setCopiedIndex] = useState(null);
  const newestQuestionRef = useRef(null);

  const messages = conversation?.messages || [];

  // Group messages into sequential turns (oldest at top, newest at bottom)
  const turns = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === 'user') {
      const nextMsg = messages[i + 1];
      const answer = nextMsg && nextMsg.role === 'assistant' ? nextMsg : null;
      turns.push({
        id: msg.id || `turn-${i}`,
        question: msg,
        answer: answer,
      });
      if (answer) i++; // skip the paired assistant message
    } else if (msg.role === 'assistant') {
      // Unpaired assistant message
      turns.push({
        id: msg.id || `turn-${i}`,
        question: null,
        answer: msg,
      });
    }
  }

  const prevTurnsCount = useRef(turns.length);

  // Scroll so the new question is cleanly visible below the top bar (top bar height 64px + 16px)
  useEffect(() => {
    if (turns.length > prevTurnsCount.current || isSearching) {
      newestQuestionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    prevTurnsCount.current = turns.length;
  }, [turns.length, isSearching]);

  const handleCopy = (text, idx) => {
    navigator.clipboard.writeText(text);
    setCopiedIndex(idx);
    setTimeout(() => setCopiedIndex(null), 2000);
  };

  const handleFollowUpSubmit = (e) => {
    if (e) e.preventDefault();
    const clean = followUp.trim();
    if (!clean || isSearching) return;
    onSendMessage(clean);
    setFollowUp('');
  };

  const getRouterDecisionText = (decision, isConversational, usedFallback) => {
    if (isConversational) return 'No search needed';
    if (usedFallback) return 'Nothing in your documents matched well enough';
    const d = (decision || '').toLowerCase();
    if (d.includes('hybrid')) return 'Answered by hybrid search';
    if (d.includes('keyword')) return 'Answered by keyword search';
    if (d.includes('semantic')) return 'Answered by dense semantic search';
    return 'Answered by document retrieval';
  };

  return (
    <div className="min-h-[calc(100vh-4rem)] pt-6 pb-20 px-6 sm:px-12 lg:px-16 max-w-5xl mx-auto flex flex-col justify-between select-none">
      {/* Turn List: Oldest at top, Newest at bottom */}
      <div className="space-y-16 flex-1">
        {turns.map((turn, idx) => {
          const isNewest = idx === turns.length - 1;
          const questionText = turn.question?.content;
          const answer = turn.answer;
          const sources = answer?.sources || [];
          const trace = answer?.trace || {};
          const latency = trace.latency_ms ?? answer?.generation?.latency_ms;
          const plannerDecision = (answer?.planner_decision || '').toLowerCase();
          const usedFallback = Boolean(answer?.used_fallback_tool);
          const isConversational =
            plannerDecision.includes('greeting') ||
            plannerDecision.includes('conversational');

          const decisionSentence = getRouterDecisionText(plannerDecision, isConversational, usedFallback);

          return (
            <div
              key={turn.id}
              className={`space-y-8 ${idx > 0 ? 'pt-16 border-t border-[#0E0E10]/15' : ''}`}
            >
              {/* Question: Inside its own turn, with scroll-margin-top 80px */}
              {questionText && (
                <div
                  ref={isNewest ? newestQuestionRef : null}
                  style={{ scrollMarginTop: '80px' }}
                  className="scroll-mt-20 select-text"
                >
                  {isNewest ? (
                    <h1 className="font-display font-black text-3xl sm:text-4xl md:text-[56px] text-[#0E0E10] tracking-tight leading-[1.1]">
                      {questionText}
                    </h1>
                  ) : (
                    <h2 className="font-display font-bold text-lg sm:text-xl md:text-[28px] text-[#6B675F] tracking-tight leading-[1.2]">
                      {questionText}
                    </h2>
                  )}
                </div>
              )}

              {/* Answer Card & Sources for this turn */}
              {answer ? (
                <div className="space-y-6">
                  {/* Answer Paper Block */}
                  <div className="bg-[#F7F4EE] border border-[#0E0E10]/15 p-6 sm:p-10 select-text">
                    {/* Body Text */}
                    <div className="font-sans text-[17.5px] leading-[1.65] text-[#0E0E10] space-y-4 max-w-[68ch]">
                      <ReactMarkdown>{answer.content || ''}</ReactMarkdown>
                    </div>

                    {/* Router decision: one plain sentence under the answer */}
                    <div className="mt-8 pt-4 border-t border-[#0E0E10]/10 flex flex-wrap items-center justify-between gap-4 font-sans text-sm text-[#6B675F]">
                      <div className="flex items-center space-x-4">
                        <span>{decisionSentence}</span>

                        {/* For conversational replies and fallbacks, show NO latency, top score, or exhibits */}
                        {!isConversational && !usedFallback && (
                          <>
                            {latency !== undefined && latency !== null && (
                              <span>
                                Latency: <strong className="font-mono text-[#0E0E10]">{latency}ms</strong>
                              </span>
                            )}
                            {answer.best_match?.score !== undefined && answer.best_match?.score !== null && (
                              <span>
                                Score: <strong className="font-mono text-[#0E0E10]">
                                  {typeof answer.best_match.score === 'number'
                                    ? answer.best_match.score.toFixed(4)
                                    : answer.best_match.score}
                                </strong>
                              </span>
                            )}
                            <span>
                              Exhibits: <strong className="font-mono text-[#0E0E10]">{sources.length}</strong>
                            </span>
                          </>
                        )}
                      </div>

                      {/* Actions: Plain text links, 14px */}
                      <div className="flex items-center space-x-5 text-sm font-sans">
                        <button
                          onClick={() => handleCopy(answer.content, idx)}
                          className="text-[#6B675F] hover:text-[#0E0E10] underline underline-offset-4 cursor-pointer transition-colors"
                        >
                          {copiedIndex === idx ? (
                            <span className="text-[#2A3BFF]">Copied</span>
                          ) : (
                            <span>Copy</span>
                          )}
                        </button>

                        {!isConversational && onNavigateTrace && (
                          <button
                            onClick={() => onNavigateTrace(answer)}
                            className="text-[#0E0E10] hover:text-[#FF4A1C] underline underline-offset-4 cursor-pointer transition-colors"
                          >
                            See how this was found
                          </button>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Horizontal Strip of Chunk Tickets (Skipped for Conversational Replies) */}
                  {!isConversational && sources.length > 0 && (
                    <div className="space-y-3">
                      <div className="flex items-center justify-between font-sans text-sm text-[#6B675F]">
                        <span>Cited sources ({sources.length})</span>
                        <span>BM25 is orange, dense is cobalt</span>
                      </div>

                      <div className="flex space-x-3 overflow-x-auto pb-4 pt-1">
                        {sources.map((src, sIdx) => (
                          <ChunkTicket
                            key={sIdx}
                            source={src}
                            index={sIdx}
                            trace={trace}
                          />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                /* Searching / Retrieval Indicator when waiting for this turn's answer */
                isSearching && (
                  <div className="bg-[#F7F4EE] border border-[#0E0E10]/15 p-6 flex items-center space-x-3">
                    <span className="w-2.5 h-2.5 rounded-full bg-[#FF4A1C] animate-ping" />
                    <span className="font-sans text-sm text-[#0E0E10]">
                      Searching document corpus and synthesizing answer...
                    </span>
                  </div>
                )
              )}
            </div>
          );
        })}
      </div>

      {/* Follow-up Underline Input */}
      <div className="mt-16 pt-8 border-t-2 border-[#0E0E10]">
        <form onSubmit={handleFollowUpSubmit} className="relative w-full">
          <div className="relative flex items-center pb-2">
            <input
              type="text"
              value={followUp}
              onChange={(e) => setFollowUp(e.target.value)}
              disabled={isSearching}
              placeholder="Ask a follow-up question..."
              className="w-full bg-transparent font-sans text-xl sm:text-2xl font-normal text-[#0E0E10] placeholder-[#6B675F]/60 focus:outline-none pr-14"
            />
            <button
              type="submit"
              disabled={!followUp.trim() || isSearching}
              className="absolute right-0 bottom-2.5 w-10 h-10 rounded-full bg-[#0E0E10] text-[#ECE8DF] hover:bg-[#FF4A1C] hover:text-[#0E0E10] transition-colors cursor-pointer disabled:opacity-30 disabled:pointer-events-none flex items-center justify-center shrink-0"
              aria-label="Send follow-up"
            >
              <ArrowRight className="w-5 h-5" />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
