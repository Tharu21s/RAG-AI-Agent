import React, { useEffect, useState, useRef } from 'react';
import gsap from 'gsap';
import { APP_NAME } from '../constants';

export function SignalLoader({ onComplete }) {
  const [percent, setPercent] = useState(0);
  const containerRef = useRef(null);
  const isReducedMotion = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const alreadySeen = typeof window !== 'undefined' && sessionStorage.getItem('signal_loader_seen') === 'true';

  useEffect(() => {
    if (alreadySeen || isReducedMotion) {
      if (onComplete) onComplete();
      return;
    }

    const obj = { val: 0 };
    const tl = gsap.timeline({
      onComplete: () => {
        sessionStorage.setItem('signal_loader_seen', 'true');
        if (onComplete) onComplete();
      },
    });

    // 0 -> 100% in 750ms
    tl.to(obj, {
      val: 100,
      duration: 0.75,
      ease: 'power2.inOut',
      onUpdate: () => {
        setPercent(Math.floor(obj.val));
      },
    });

    // Wipe up in 350ms (total duration < 1.15s)
    tl.to(containerRef.current, {
      clipPath: 'inset(0 0 100% 0)',
      duration: 0.38,
      ease: 'power3.inOut',
    });
  }, [alreadySeen, isReducedMotion, onComplete]);

  if (alreadySeen || isReducedMotion) return null;

  return (
    <div
      ref={containerRef}
      className="fixed inset-0 z-50 bg-[#0E0E10] text-[#ECE8DF] flex flex-col justify-between p-8 md:p-12 select-none"
      style={{ clipPath: 'inset(0 0 0 0)' }}
      aria-label="Application loading"
    >
      <div className="flex items-center justify-between text-xs font-mono uppercase tracking-widest text-[#6B675F]">
        <span>{APP_NAME}</span>
        <span>INITIALIZING VECTOR SPACE</span>
      </div>

      <div className="flex items-end justify-between">
        <h1 className="font-display text-4xl md:text-7xl font-bold tracking-tight text-[#ECE8DF]">
          SIGNAL<span className="text-[#FF4A1C]">.</span>
        </h1>
        <div className="font-mono text-5xl md:text-8xl font-bold text-[#FF4A1C]">
          {String(percent).padStart(3, '0')}%
        </div>
      </div>
    </div>
  );
}
