import React, { useState, useEffect, useRef } from 'react';

const CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*()_+-=[]{}|;:,.<>?';

/**
 * TextScramble: Scrambles text for exactly 400ms on first mount, then resolves plain.
 * Rule: NEVER re-animate on subsequent re-renders.
 */
export function TextScramble({ text = '', duration = 400, onComplete, className = '' }) {
  const [displayText, setDisplayText] = useState(text);
  const hasResolvedRef = useRef(false);

  useEffect(() => {
    // If already resolved once, never re-scramble
    if (hasResolvedRef.current) {
      setDisplayText(text);
      return;
    }

    const isReduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (isReduced || !text) {
      hasResolvedRef.current = true;
      setDisplayText(text);
      if (onComplete) onComplete();
      return;
    }

    const startTime = performance.now();
    let frameId;

    const tick = (now) => {
      const elapsed = now - startTime;
      const progress = Math.min(1, elapsed / duration);

      if (progress >= 1) {
        hasResolvedRef.current = true;
        setDisplayText(text);
        if (onComplete) onComplete();
        return;
      }

      // Generate scrambled string where characters before progress * length are resolved
      const resolveIndex = Math.floor(progress * text.length);
      let result = '';

      for (let i = 0; i < text.length; i++) {
        const char = text[i];
        if (char === ' ' || char === '\n' || i < resolveIndex) {
          result += char;
        } else {
          result += CHARS[Math.floor(Math.random() * CHARS.length)];
        }
      }

      setDisplayText(result);
      frameId = requestAnimationFrame(tick);
    };

    frameId = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(frameId);
    };
  }, [text, duration, onComplete]);

  return <span className={className}>{displayText}</span>;
}
