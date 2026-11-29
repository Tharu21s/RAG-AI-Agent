import React, { useState, useRef, useEffect } from 'react';
import { ArrowRight } from 'lucide-react';
import { SignalCanvas } from './SignalCanvas';

export function SignalAskView({ onSubmitQuery, isSearching = false }) {
  const [query, setQuery] = useState('');
  const [isDiving, setIsDiving] = useState(false);
  const inputRef = useRef(null);

  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.focus();
    }
  }, []);

  const handleSubmit = (e) => {
    if (e) e.preventDefault();
    const clean = query.trim();
    if (!clean || isSearching) return;

    setIsDiving(true);
    setTimeout(() => {
      onSubmitQuery(clean);
    }, 450);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const tryLinks = [
    { label: 'Slide 1 summary', query: 'What content does slide 1 contain in Zeroth Review PDF?' },
    { label: 'Candidate dossier', query: 'What are the candidate’s primary technical skills and projects?' },
    { label: 'Architecture & fusion', query: 'How does the hybrid RRF algorithm combine BM25 and dense scores?' },
  ];

  return (
    <div className="relative min-h-[calc(100vh-4rem)] w-full flex items-center justify-between px-6 sm:px-12 lg:px-16 overflow-hidden select-none">
      {/* Canvas sits BEHIND content (z-index 0, pointer-events none).
          Right ~55% of the viewport on desktop, faded toward the text column */}
      <div className="absolute inset-0 z-0 pointer-events-none">
        <SignalCanvas isDiving={isDiving} isSearching={isSearching} />
      </div>

      {/* Left Content Column (z-index 1, max-width 680px, vertically centered) */}
      <div className="relative z-10 w-full max-w-[680px] py-12 flex flex-col justify-center">
        {/* Headline: Two lines max, Ink color with just "documents" in orange */}
        <h1
          className="font-display font-black text-[#0E0E10] tracking-tight leading-[0.98] select-text"
          style={{
            fontSize: 'clamp(40px, min(7vw, 11vh), 112px)',
          }}
        >
          Ask your <br />
          <span className="text-[#FF4A1C]">documents.</span>
        </h1>

        {/* Subline: One sentence, 18px, graphite, max 48ch */}
        <p className="font-sans text-[18px] text-[#6B675F] max-w-[48ch] mt-5 leading-relaxed">
          Grounded answers retrieved from local files with dual-lane search and rank fusion.
        </p>

        {/* Large Clean Input Field */}
        <form onSubmit={handleSubmit} className="mt-10 w-full">
          <div className="relative flex items-center border-b-2 border-[#0E0E10] pb-3 focus-within:border-[#FF4A1C] transition-colors">
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isSearching}
              placeholder="Search knowledge or ask a question..."
              className="w-full bg-transparent font-sans text-[22px] sm:text-[28px] font-normal text-[#0E0E10] placeholder-[#6B675F]/60 focus:outline-none pr-14"
              aria-label="Query input"
            />

            {/* Round Arrow Submit Button */}
            <button
              type="submit"
              disabled={!query.trim() || isSearching}
              className="absolute right-0 bottom-2.5 w-10 h-10 rounded-full bg-[#0E0E10] text-[#ECE8DF] hover:bg-[#FF4A1C] hover:text-[#0E0E10] transition-colors duration-200 cursor-pointer disabled:opacity-30 disabled:pointer-events-none flex items-center justify-center shrink-0"
              aria-label="Submit query"
            >
              <ArrowRight className="w-5 h-5" />
            </button>
          </div>

          {/* 3 Plain Underlined Text Links ("Try:") */}
          <div className="mt-5 flex flex-wrap items-center gap-x-2 gap-y-1 font-sans text-sm text-[#6B675F]">
            <span>Try:</span>
            {tryLinks.map((item, idx) => (
              <React.Fragment key={idx}>
                <button
                  type="button"
                  onClick={() => {
                    setQuery(item.query);
                    setIsDiving(true);
                    setTimeout(() => onSubmitQuery(item.query), 450);
                  }}
                  className="underline underline-offset-4 hover:text-[#0E0E10] hover:decoration-[#FF4A1C] transition-colors cursor-pointer text-left"
                >
                  {item.label}
                </button>
                {idx < tryLinks.length - 1 && <span className="opacity-40">•</span>}
              </React.Fragment>
            ))}
          </div>
        </form>
      </div>

      {/* Illustrative Projection Note: Small 12px note at bottom-right */}
      <div className="absolute bottom-4 right-6 z-10 pointer-events-none select-none font-sans text-[12px] text-[#6B675F]">
        <span>illustrative projection</span>
      </div>
    </div>
  );
}
