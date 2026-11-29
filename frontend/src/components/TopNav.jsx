import React, { useState } from 'react';
import {
  Sliders,
  Plus,
  Copy,
  Check,
  ChevronRight,
  Activity,
  Layers,
  Sparkles,
  Server,
} from 'lucide-react';

export function TopNav({
  activeView,
  activeConversationId,
  isDetailsOpen,
  onToggleDetails,
  onNewChat,
  backendConnected,
}) {
  const [copied, setCopied] = useState(false);

  const handleCopyId = () => {
    if (!activeConversationId) return;
    navigator.clipboard.writeText(activeConversationId);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const getPageTitle = () => {
    switch (activeView) {
      case 'chat':
        return 'Chat Workspace';
      case 'documents':
        return 'Knowledge Base & Ingestion';
      case 'observability':
        return 'Observability & Execution Analytics';
      case 'settings':
        return 'System Specifications & Settings';
      default:
        return 'Workspace';
    }
  };

  return (
    <header className="h-13 border-b border-white/[0.06] bg-[#0A0C10]/90 backdrop-blur-md px-5 flex items-center justify-between z-10 shrink-0 select-none">
      {/* Left: Breadcrumbs */}
      <div className="flex items-center space-x-2 text-xs truncate">
        <span className="text-slate-500 font-mono text-[11px]">Reasoning AI</span>
        <ChevronRight className="w-3 h-3 text-slate-600 shrink-0" />
        <span className="font-medium text-slate-200 tracking-tight">{getPageTitle()}</span>

        {activeView === 'chat' && activeConversationId && (
          <>
            <ChevronRight className="w-3 h-3 text-slate-600 shrink-0" />
            <button
              onClick={handleCopyId}
              title="Click to copy conversation_id"
              className="flex items-center space-x-1 font-mono text-[10px] text-slate-400 bg-white/[0.04] hover:bg-white/[0.08] px-2 py-0.5 rounded border border-white/[0.06] transition cursor-pointer"
            >
              <span className="truncate max-w-[130px]">{activeConversationId}</span>
              {copied ? <Check className="w-2.5 h-2.5 text-[#29C995]" /> : <Copy className="w-2.5 h-2.5 text-slate-500" />}
            </button>
          </>
        )}
      </div>

      {/* Right Controls */}
      <div className="flex items-center space-x-2 shrink-0">
        {/* Backend health status badge */}
        <div className="hidden sm:flex items-center space-x-1.5 px-2 py-1 rounded bg-white/[0.03] border border-white/[0.06] text-[10px] font-mono text-slate-400">
          <span
            className={`w-1.5 h-1.5 rounded-full ${
              backendConnected ? 'bg-[#29C995] shadow-[0_0_6px_#29C995]' : 'bg-[#F07178]'
            }`}
          />
          <span>{backendConnected ? '127.0.0.1:8000' : 'Disconnected'}</span>
        </div>

        {activeView === 'chat' && (
          <>
            <button
              onClick={onNewChat}
              className="flex items-center space-x-1 px-2.5 py-1.5 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-slate-300 hover:text-white text-xs font-medium border border-white/[0.06] transition cursor-pointer"
              title="Start a new chat thread"
            >
              <Plus className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">New Thread</span>
            </button>

            <button
              onClick={onToggleDetails}
              className={`flex items-center space-x-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition cursor-pointer ${
                isDetailsOpen
                  ? 'bg-[#7C8CFF]/10 text-[#7C8CFF] border-[#7C8CFF]/30 shadow-[0_0_8px_rgba(124,140,255,0.15)]'
                  : 'bg-white/[0.04] hover:bg-white/[0.08] text-slate-300 hover:text-white border-white/[0.06]'
              }`}
              title="Toggle execution diagnostics side drawer"
            >
              <Sliders className="w-3.5 h-3.5 text-[#7C8CFF]" />
              <span className="hidden sm:inline">Trace Drawer</span>
            </button>
          </>
        )}
      </div>
    </header>
  );
}
