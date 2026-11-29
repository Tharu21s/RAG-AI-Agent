import React, { useState, useRef, useEffect } from 'react';
import { Send, CornerDownLeft, Sparkles, Terminal } from 'lucide-react';

export function MessageInput({ onSendMessage, disabled }) {
  const [text, setText] = useState('');
  const textareaRef = useRef(null);

  // Auto-resize textarea height smoothly
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
    }
  }, [text]);

  const handleSubmit = (e) => {
    if (e) e.preventDefault();
    if (!text.trim() || disabled) return;
    onSendMessage(text);
    setText('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="p-4 bg-[#08090C]/90 border-t border-white/[0.06] backdrop-blur-md">
      <form onSubmit={handleSubmit} className="max-w-4xl mx-auto">
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-xl focus-within:border-[#7C8CFF]/60 focus-within:ring-1 focus-within:ring-[#7C8CFF]/20 transition shadow-elevated">
          {/* Main Input Textarea */}
          <textarea
            ref={textareaRef}
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder="Ask about your resume, projects, technical skills, or ingested documents..."
            className="w-full bg-transparent text-[#F1F3F7] placeholder-slate-500 text-sm px-4 pt-3.5 pb-2 resize-none outline-none focus:ring-0 max-h-44 disabled:opacity-50"
          />

          {/* Bottom Action Strip */}
          <div className="flex items-center justify-between px-3.5 pb-2.5 pt-1 text-[11px] border-t border-white/[0.04]">
            {/* Status & Engine Info */}
            <div className="flex items-center space-x-2 text-slate-500 font-mono text-[10px]">
              <span className="flex items-center space-x-1">
                <Sparkles className="w-3 h-3 text-[#7C8CFF]" />
                <span className="text-slate-400">Qwen 3.5 4B</span>
              </span>
              <span>•</span>
              <span>MiniLM Dense + BM25 RRF</span>
            </div>

            {/* Submit & Shortcut */}
            <div className="flex items-center space-x-2">
              <span className="hidden sm:inline-flex items-center text-[10px] text-slate-500 font-mono">
                <CornerDownLeft className="w-2.5 h-2.5 mr-1" /> Return
              </span>

              <button
                type="submit"
                disabled={!text.trim() || disabled}
                className={`p-1.5 px-3 rounded-lg text-white transition flex items-center space-x-1.5 text-xs font-medium cursor-pointer ${
                  text.trim() && !disabled
                    ? 'bg-[#7C8CFF] hover:bg-[#6878F5] text-black font-semibold shadow-md shadow-[#7C8CFF]/20'
                    : 'bg-white/[0.04] text-slate-500 border border-white/[0.05] cursor-not-allowed'
                }`}
              >
                {disabled ? (
                  <>
                    <div className="w-3 h-3 border-2 border-black/30 border-t-black rounded-full animate-spin" />
                    <span className="font-mono text-[10px]">Reasoning...</span>
                  </>
                ) : (
                  <>
                    <span className="font-sans text-xs">Run</span>
                    <Send className="w-3 h-3" />
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      </form>
    </div>
  );
}
