import React from 'react';
import { APP_NAME } from '../constants';

export function SignalTopNav({ onOpenMenu, onNewChat }) {
  return (
    <header className="fixed top-0 left-0 right-0 z-30 h-16 bg-[#ECE8DF] border-b border-[#0E0E10]/15 flex items-center justify-between px-6 md:px-12 select-none">
      {/* Left: Wordmark only */}
      <button
        onClick={onNewChat}
        className="group flex items-center space-x-2 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-[#0E0E10]"
        title="SIGNAL Home"
      >
        <span className="font-display font-extrabold text-2xl tracking-tight text-[#0E0E10] group-hover:text-[#FF4A1C] transition-colors">
          {APP_NAME}
        </span>
        <span className="w-1.5 h-1.5 rounded-full bg-[#FF4A1C]" />
      </button>

      {/* Right: MENU button only */}
      <button
        onClick={onOpenMenu}
        aria-label="Open Navigation Menu"
        className="flex items-center space-x-2 px-4 py-2 bg-[#0E0E10] text-[#ECE8DF] hover:bg-[#FF4A1C] hover:text-[#0E0E10] transition-colors duration-200 cursor-pointer text-xs font-mono font-bold uppercase tracking-widest"
      >
        <span>MENU</span>
        <span className="w-1.5 h-1.5 bg-current" />
      </button>
    </header>
  );
}
