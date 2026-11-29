import React, { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useLocation } from 'react-router-dom';
import gsap from 'gsap';
import { Trash2, X, Plus } from 'lucide-react';
import { APP_NAME } from '../constants';
import { checkHealth } from '../services/api';

export function SignalMenuOverlay({
  isOpen,
  onClose,
  onNavigate,
  conversations = [],
  onDeleteConversation,
}) {
  const overlayRef = useRef(null);
  const linksRef = useRef([]);
  const [health, setHealth] = useState({ ok: false, latency: null });
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    let mounted = true;
    const testHealth = async () => {
      const start = performance.now();
      try {
        const res = await checkHealth();
        const elapsed = Math.round(performance.now() - start);
        if (mounted) setHealth({ ok: res.status === 'ok', latency: elapsed });
      } catch {
        if (mounted) setHealth({ ok: false, latency: null });
      }
    };
    testHealth();
    const interval = setInterval(testHealth, 25000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  // Handle Escape key
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && isOpen) {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  // Animate wipe and links with GSAP
  useEffect(() => {
    const overlay = overlayRef.current;
    if (!overlay) return;

    if (isOpen) {
      document.body.style.overflow = 'hidden';

      gsap.fromTo(
        overlay,
        { clipPath: 'inset(0 0 100% 0)' },
        { clipPath: 'inset(0 0 0% 0)', duration: 0.6, ease: 'power3.inOut' }
      );

      gsap.fromTo(
        linksRef.current.filter(Boolean),
        { y: 40, opacity: 0 },
        { y: 0, opacity: 1, duration: 0.5, stagger: 0.08, delay: 0.25, ease: 'power3.out' }
      );
    } else {
      document.body.style.overflow = '';
      gsap.to(overlay, {
        clipPath: 'inset(0 0 100% 0)',
        duration: 0.45,
        ease: 'power3.inOut',
      });
    }
  }, [isOpen]);

  const navLinks = [
    { path: '/', label: 'Ask', desc: 'Vector space query and dual-lane retrieval' },
    { path: '/archive', label: 'Archive', desc: 'Indexed document corpus & chunk management' },
    { path: '/trace', label: 'Trace', desc: 'Execution telemetry, RRF consensus & ledger' },
    { path: '/about', label: 'About', desc: 'System architecture & model specifications' },
  ];

  const handleLinkClick = (path) => {
    if (onNavigate) {
      onNavigate(path);
    } else {
      onClose();
      navigate(path);
    }
  };

  return (
    <div
      ref={overlayRef}
      className={`fixed inset-0 z-40 bg-[#0E0E10] text-[#ECE8DF] flex flex-col justify-between p-6 md:p-12 select-none pointer-events-auto ${
        isOpen ? 'visible' : 'pointer-events-none'
      }`}
      style={{ clipPath: 'inset(0 0 100% 0)' }}
      role="dialog"
      aria-modal="true"
      aria-label="Navigation Menu"
    >
      {/* Top Bar inside Overlay */}
      <div className="flex items-center justify-between pb-6 border-b border-[#ECE8DF]/15">
        <div className="flex items-center space-x-6">
          <div className="flex items-center space-x-3">
            <span className="font-display font-black text-2xl tracking-tight text-[#ECE8DF]">
              {APP_NAME}
            </span>
          </div>

          {/* System status inside overlay */}
          <div className="flex items-center space-x-2 font-sans text-sm text-[#ECE8DF]/80">
            <span
              className={`w-2 h-2 rounded-full ${
                health.ok ? 'bg-[#2A3BFF]' : 'bg-[#FF4A1C]'
              }`}
            />
            <span>{health.ok ? 'System online' : 'System disconnected'}</span>
            {health.latency !== null && (
              <span className="font-mono text-xs text-[#6B675F]">
                ({health.latency}ms)
              </span>
            )}
          </div>
        </div>

        <button
          onClick={onClose}
          className="flex items-center space-x-2 px-3 py-1.5 border border-[#ECE8DF]/20 hover:border-[#FF4A1C] hover:text-[#FF4A1C] transition cursor-pointer font-mono text-xs uppercase tracking-widest"
          aria-label="Close menu"
        >
          <span>Close</span>
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Main Menu Grid: Huge Links on Left, Thread Archive on Right */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-8 py-8 md:py-12 overflow-y-auto">
        {/* Left Column: Huge Navigation Links */}
        <nav className="lg:col-span-7 flex flex-col justify-center space-y-4 md:space-y-6">
          {navLinks.map((link, idx) => {
            const active = location.pathname === link.path;
            return (
              <div
                key={link.path}
                ref={(el) => (linksRef.current[idx] = el)}
                className="group"
              >
                <button
                  onClick={() => handleLinkClick(link.path)}
                  className="text-left w-full focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF4A1C] cursor-pointer"
                >
                  <div className="flex items-baseline space-x-4">
                    <span className="font-mono text-xs md:text-sm text-[#6B675F] group-hover:text-[#FF4A1C] transition-colors">
                      0{idx + 1}
                    </span>
                    <span
                      className={`font-display text-4xl sm:text-6xl md:text-7xl lg:text-8xl font-black tracking-tight uppercase leading-none transition-transform duration-300 group-hover:translate-x-2 ${
                        active ? 'text-[#FF4A1C]' : 'text-[#ECE8DF]'
                      }`}
                    >
                      {link.label}
                    </span>
                  </div>
                  <p className="font-sans text-sm md:text-base text-[#6B675F] pl-8 md:pl-12 mt-1">
                    {link.desc}
                  </p>
                </button>
              </div>
            );
          })}
        </nav>

        {/* Right Column: Signal Query History (Threads) */}
        <div className="lg:col-span-5 flex flex-col border-t lg:border-t-0 lg:border-l border-[#ECE8DF]/15 pt-6 lg:pt-0 lg:pl-10">
          <div className="flex items-center justify-between pb-3 mb-3 border-b border-[#ECE8DF]/10">
            <span className="font-sans text-sm font-medium text-[#ECE8DF]">
              Saved query threads ({conversations.length})
            </span>
            <button
              onClick={() => handleLinkClick('/')}
              className="inline-flex items-center space-x-1.5 font-sans text-sm text-[#FF4A1C] hover:underline cursor-pointer"
            >
              <Plus className="w-4 h-4" />
              <span>New query</span>
            </button>
          </div>

          <div className="flex-1 overflow-y-auto space-y-2 pr-2 max-h-[45vh] lg:max-h-[60vh]">
            {conversations.length === 0 ? (
              <p className="font-sans text-sm text-[#6B675F] py-8">
                No active query threads found.
              </p>
            ) : (
              conversations.map((conv, idx) => {
                const active = location.pathname === `/c/${conv.id}`;
                return (
                  <div
                    key={conv.id}
                    onClick={() => handleLinkClick(`/c/${conv.id}`)}
                    className={`group flex items-start justify-between p-3 border transition cursor-pointer ${
                      active
                        ? 'border-[#FF4A1C] bg-[#FF4A1C]/10 text-[#ECE8DF]'
                        : 'border-[#ECE8DF]/10 hover:border-[#ECE8DF]/40 hover:bg-[#ECE8DF]/5 text-[#ECE8DF]'
                    }`}
                  >
                    <div className="min-w-0 flex-1 pr-3">
                      <div className="flex items-center space-x-2">
                        <span className="font-mono text-xs text-[#6B675F]">
                          #{String(conversations.length - idx).padStart(2, '0')}
                        </span>
                        <span className="font-mono text-xs text-[#FF4A1C]">
                          {conv.messages?.length || 0} signals
                        </span>
                      </div>
                      <p className="font-sans text-sm font-medium truncate mt-1 text-[#ECE8DF]">
                        {conv.title || 'Untitled query'}
                      </p>
                    </div>

                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteConversation(conv.id);
                      }}
                      title="Delete thread"
                      className="opacity-0 group-hover:opacity-100 p-1 text-[#6B675F] hover:text-[#FF4A1C] transition cursor-pointer"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* Footer Info */}
      <div className="pt-4 border-t border-[#ECE8DF]/15 flex flex-col sm:flex-row items-center justify-between text-sm font-sans text-[#6B675F] gap-2">
        <div className="flex items-center space-x-4">
          <span>BM25: orange</span>
          <span>•</span>
          <span>Dense: cobalt</span>
          <span>•</span>
          <span>RRF: ink</span>
        </div>
        <span className="font-mono text-xs">Esc to close</span>
      </div>
    </div>
  );
}
