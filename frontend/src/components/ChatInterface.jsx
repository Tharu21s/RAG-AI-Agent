import React, { useRef, useEffect, useState } from 'react';
import {
  Sparkles,
  Sliders,
  AlertCircle,
  Plus,
  Briefcase,
  Code,
  GraduationCap,
  Award,
  Terminal,
  Copy,
  Check,
  Cpu,
  Layers,
  ArrowRight,
} from 'lucide-react';
import { MessageItem } from './MessageItem';
import { MessageInput } from './MessageInput';
import { ReasoningEngineGraphic } from './ReasoningEngineGraphic';

const PROMPT_SUGGESTIONS = [
  {
    category: 'PROJECTS',
    title: 'Explore My Projects',
    query: 'What projects have I worked on?',
    icon: Briefcase,
    color: 'text-[#7C8CFF]',
    borderColor: 'hover:border-[#7C8CFF]/50',
  },
  {
    category: 'SKILLS',
    title: 'Find Technical Skills',
    query: 'What technical skills are in my resume?',
    icon: Code,
    color: 'text-[#35C9E8]',
    borderColor: 'hover:border-[#35C9E8]/50',
  },
  {
    category: 'EDUCATION',
    title: 'Review Education Details',
    query: 'Where did I receive my education?',
    icon: GraduationCap,
    color: 'text-[#A0A8B7]',
    borderColor: 'hover:border-white/30',
  },
  {
    category: 'CERTIFICATIONS',
    title: 'Search Certifications',
    query: 'What certifications do I hold currently?',
    icon: Award,
    color: 'text-[#E9B65C]',
    borderColor: 'hover:border-[#E9B65C]/50',
  },
];

export function ChatInterface({
  messages,
  loading,
  error,
  activeConversationId,
  isDetailsOpen,
  onToggleDetails,
  onInspectTrace,
  onInspectSource,
  onSendMessage,
  onNewChat,
}) {
  const messagesEndRef = useRef(null);

  // Auto-scroll to bottom of chat when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  return (
    <div className="flex-1 flex flex-col h-full bg-[#08090C] bg-grid-technical overflow-hidden relative">
      {/* Messages Scroll Area */}
      <div className="flex-1 overflow-y-auto px-4 md:px-8 py-6">
        {messages.length === 0 ? (
          /* Empty / Hero State */
          <div className="max-w-2xl mx-auto h-full flex flex-col items-center justify-center text-center py-6">
            <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-white/[0.04] border border-white/[0.08] text-[11px] font-mono text-[#7C8CFF] mb-3">
              <Sparkles className="w-3 h-3 text-[#7C8CFF]" />
              <span>Grounded Knowledge Retrieval Platform</span>
            </div>

            <h3 className="text-2xl font-bold text-white tracking-tight mb-2">
              Reasoning Intelligence Engine
            </h3>
            <p className="text-xs text-slate-400 max-w-md mb-2 leading-relaxed">
              Synthesizing answers with local Ollama Qwen 3.5 4B, ChromaDB dense vector indexing, and dynamic BM25 Reciprocal Rank Fusion.
            </p>

            {/* Custom Interactive SVG Pipeline Visual */}
            <ReasoningEngineGraphic />

            {/* Suggested Prompt Chips */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full max-w-xl text-left mt-2">
              {PROMPT_SUGGESTIONS.map((item, idx) => {
                const Icon = item.icon;
                return (
                  <button
                    key={idx}
                    onClick={() => onSendMessage(item.query)}
                    className={`p-3 rounded-xl bg-[#0D1015] border border-white/[0.07] ${item.borderColor} hover:bg-[#11151C] transition duration-150 cursor-pointer group shadow-subtle`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <div className="flex items-center space-x-2">
                        <Icon className={`w-3.5 h-3.5 ${item.color}`} />
                        <span className="text-xs font-semibold text-slate-200 group-hover:text-white transition">
                          {item.title}
                        </span>
                      </div>
                      <span className="font-mono text-[9px] text-slate-500 uppercase">{item.category}</span>
                    </div>
                    <p className="text-[11px] text-slate-400 font-mono mt-0.5 group-hover:text-slate-300 transition line-clamp-1">
                      "{item.query}"
                    </p>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          /* Message Stream */
          <div className="max-w-4xl mx-auto pt-2">
            {messages.map((msg) => (
              <MessageItem
                key={msg.id}
                message={msg}
                onInspectTrace={(m) => onInspectTrace && onInspectTrace(m)}
                onInspectSource={(s) => onInspectSource && onInspectSource(s)}
              />
            ))}

            {/* Step Loading State */}
            {loading && (
              <div className="flex items-start max-w-3xl space-x-3 mb-6 animate-pulse">
                <div className="w-7 h-7 rounded-lg bg-[#7C8CFF]/20 border border-[#7C8CFF]/30 flex items-center justify-center text-[#7C8CFF] shrink-0 mt-0.5">
                  <Cpu className="w-3.5 h-3.5 animate-spin" />
                </div>
                <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.08] shadow-elevated text-xs text-slate-300 space-y-2 flex-1">
                  <div className="flex items-center justify-between border-b border-white/[0.05] pb-2">
                    <span className="font-semibold text-white flex items-center space-x-2">
                      <span className="w-2 h-2 rounded-full bg-[#7C8CFF] animate-ping" />
                      <span>Reasoning Pipeline In Progress</span>
                    </span>
                    <span className="font-mono text-[10px] text-[#7C8CFF]">Step 3 of 4</span>
                  </div>

                  <div className="space-y-1 text-[11px] font-mono text-slate-400">
                    <div className="flex items-center space-x-2 text-[#29C995]">
                      <span>✓</span>
                      <span>Planner intent & section targeting detected</span>
                    </div>
                    <div className="flex items-center space-x-2 text-[#29C995]">
                      <span>✓</span>
                      <span>ChromaDB dense vectors & BM25 lexical candidates retrieved</span>
                    </div>
                    <div className="flex items-center space-x-2 text-[#7C8CFF] animate-pulse">
                      <span>→</span>
                      <span>Computing Reciprocal Rank Fusion & section prioritization...</span>
                    </div>
                    <div className="flex items-center space-x-2 text-slate-600">
                      <span>○</span>
                      <span>Grounded answer synthesis via local Ollama Qwen 3.5 4B</span>
                    </div>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        )}

        {/* Error Alert Banner */}
        {error && (
          <div className="max-w-4xl mx-auto my-3 p-3.5 rounded-xl bg-[#F07178]/10 border border-[#F07178]/30 text-[#F07178] text-xs flex items-center justify-between shadow-lg">
            <div className="flex items-center space-x-2.5">
              <AlertCircle className="w-4 h-4 text-[#F07178] shrink-0" />
              <span>{error}</span>
            </div>
          </div>
        )}
      </div>

      {/* Message Input Composer */}
      <MessageInput onSendMessage={onSendMessage} disabled={loading} />
    </div>
  );
}
