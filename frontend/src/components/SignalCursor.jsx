import React, { useEffect, useRef } from 'react';
import gsap from 'gsap';

export function SignalCursor() {
  const dotRef = useRef(null);
  const ringRef = useRef(null);

  useEffect(() => {
    // Check for reduced motion
    const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    // Check for touch / coarse pointer
    const isTouch = window.matchMedia('(pointer: coarse)').matches || 'ontouchstart' in window;

    if (prefersReducedMotion || isTouch) return;

    const dot = dotRef.current;
    const ring = ringRef.current;
    if (!dot || !ring) return;

    // Use GSAP quickTo for 60fps performance
    const setDotX = gsap.quickTo(dot, 'x', { duration: 0.1, ease: 'power3.out' });
    const setDotY = gsap.quickTo(dot, 'y', { duration: 0.1, ease: 'power3.out' });
    const setRingX = gsap.quickTo(ring, 'x', { duration: 0.35, ease: 'power3.out' });
    const setRingY = gsap.quickTo(ring, 'y', { duration: 0.35, ease: 'power3.out' });

    let isHovering = false;

    const onMouseMove = (e) => {
      setDotX(e.clientX);
      setDotY(e.clientY);
      setRingX(e.clientX);
      setRingY(e.clientY);

      // Check if target or parent is interactive
      const target = e.target;
      const interactive = target && (
        target.closest('button') ||
        target.closest('a') ||
        target.closest('input') ||
        target.closest('textarea') ||
        target.closest('[role="button"]') ||
        target.closest('[data-cursor="interactive"]')
      );

      if (interactive && !isHovering) {
        isHovering = true;
        gsap.to(ring, {
          scale: 1.8,
          borderColor: '#FF4A1C',
          backgroundColor: 'rgba(255, 74, 28, 0.12)',
          duration: 0.25,
          ease: 'power2.out',
        });
        gsap.to(dot, { scale: 0.5, duration: 0.2 });
      } else if (!interactive && isHovering) {
        isHovering = false;
        gsap.to(ring, {
          scale: 1,
          borderColor: '#0E0E10',
          backgroundColor: 'transparent',
          duration: 0.25,
          ease: 'power2.out',
        });
        gsap.to(dot, { scale: 1, duration: 0.2 });
      }
    };

    window.addEventListener('mousemove', onMouseMove, { passive: true });
    return () => {
      window.removeEventListener('mousemove', onMouseMove);
    };
  }, []);

  return (
    <div className="signal-cursor pointer-events-none fixed inset-0 z-50 overflow-hidden select-none" aria-hidden="true">
      {/* Central Solid Dot */}
      <div
        ref={dotRef}
        className="fixed top-0 left-0 -ml-1 -mt-1 w-2 h-2 rounded-full bg-[#0E0E10] pointer-events-none will-change-transform"
      />
      {/* Surrounding Snap Ring */}
      <div
        ref={ringRef}
        className="fixed top-0 left-0 -ml-4 -mt-4 w-8 h-8 rounded-full border border-[#0E0E10] pointer-events-none will-change-transform transition-[background-color] duration-150"
      />
    </div>
  );
}
