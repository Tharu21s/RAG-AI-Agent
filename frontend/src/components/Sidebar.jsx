import React, { useEffect, useState, useMemo } from 'react';
import {
  MessageSquare,
  Plus,
  Files,
  Settings,
  Trash2,
  Cpu,
  RefreshCw,
  Search,
  PanelLeftClose,
  PanelLeft,
  Activity,
  Layers,
  Database,
} from 'lucide-react';
import { checkHealth } from '../services/api';
import { groupConversationsByDate } from '../utils/formatters';

export function Sidebar({
  activeView,
  setActiveView,
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewChat,
  onDeleteConversation,
  collapsed,
  onToggleCollapse,
}) {
  const [backendStatus, setBackendStatus] = useState({ checking: true, ok: false, latency: null });
  const [searchFilter, setSearchFilter] = useState('');

  const testHealth = async () => {
    setBackendStatus((prev) => ({ ...prev, checking: true }));
    const start = performance.now();
    try {
      const res = await checkHealth();
      const elapsed = Math.round(performance.now() - start);
      setBackendStatus({ checking: false, ok: res.status === 'ok', latency: elapsed });
    } catch {
      setBackendStatus({ checking: false, ok: false, latency: null });
    }
  };

  useEffect(() => {
    testHealth();
    const interval = setInterval(testHealth, 25000);
    return () => clearInterval(interval);
  }, []);

  // Filter conversations
  const filteredConversations = useMemo(() => {
    if (!searchFilter.trim()) return conversations;
    const q = searchFilter.toLowerCase();
    return conversations.filter(
      (c) => (c.title || '').toLowerCase().includes(q) || (c.id || '').toLowerCase().includes(q)
    );
  }, [conversations, searchFilter]);

  // Group conversations by date
  const grouped = useMemo(() => {
    return groupConversationsByDate(filteredConversations);
  }, [filteredConversations]);

  if (collapsed) {
    return (
      <aside className="w-16 bg-[#0A0C10] border-r border-white/[0.07] flex flex-col items-center py-4 justify-between h-screen shrink-0 select-none transition-all duration-200">
        <div className="flex flex-col items-center space-y-4">
          <button
            onClick={onToggleCollapse}
            title="Expand Sidebar (⌘B)"
            className="p-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-slate-300 hover:text-white transition cursor-pointer"
          >
            <PanelLeft className="w-4 h-4" />
          </button>

          <button
            onClick={() => {
              onNewChat();
              setActiveView('chat');
            }}
            title="New Thread (⌘N)"
            className="p-2.5 rounded-xl bg-[#7C8CFF] hover:bg-[#6878F5] text-black shadow-lg shadow-[#7C8CFF]/20 transition cursor-pointer font-bold"
          >
            <Plus className="w-4 h-4" />
          </button>

          <div className="w-8 h-[1px] bg-white/[0.08]" />

          <button
            onClick={() => setActiveView('chat')}
            title="Chat Workspace"
            className={`p-2.5 rounded-lg transition cursor-pointer ${
              activeView === 'chat'
                ? 'bg-white/[0.08] text-[#7C8CFF]'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <MessageSquare className="w-4 h-4" />
          </button>

          <button
            onClick={() => setActiveView('documents')}
            title="Knowledge Base & Ingestion"
            className={`p-2.5 rounded-lg transition cursor-pointer ${
              activeView === 'documents'
                ? 'bg-white/[0.08] text-[#7C8CFF]'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <Database className="w-4 h-4" />
          </button>

          <button
            onClick={() => setActiveView('observability')}
            title="Agent Observability Analytics"
            className={`p-2.5 rounded-lg transition cursor-pointer ${
              activeView === 'observability'
                ? 'bg-white/[0.08] text-[#7C8CFF]'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <Activity className="w-4 h-4" />
          </button>

          <button
            onClick={() => setActiveView('settings')}
            title="System Specifications & Settings"
            className={`p-2.5 rounded-lg transition cursor-pointer ${
              activeView === 'settings'
                ? 'bg-white/[0.08] text-[#7C8CFF]'
                : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]'
            }`}
          >
            <Settings className="w-4 h-4" />
          </button>
        </div>

        {/* Minimized Status Dot */}
        <div
          title={backendStatus.ok ? `Backend Connected (${backendStatus.latency}ms)` : 'Backend Offline'}
          className="p-2 cursor-pointer"
          onClick={testHealth}
        >
          <span
            className={`w-2 h-2 rounded-full block ${
              backendStatus.checking
                ? 'bg-[#E9B65C] animate-pulse'
                : backendStatus.ok
                ? 'bg-[#29C995] shadow-[0_0_8px_#29C995]'
                : 'bg-[#F07178] shadow-[0_0_8px_#F07178]'
            }`}
          />
        </div>
      </aside>
    );
  }

  return (
    <aside className="w-72 bg-[#0A0C10] border-r border-white/[0.07] flex flex-col h-screen select-none shrink-0 transition-all duration-200">
      {/* Brand Header */}
      <div className="p-3.5 border-b border-white/[0.06] flex items-center justify-between">
        <div className="flex items-center space-x-2.5">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-[#7C8CFF] to-[#35C9E8] flex items-center justify-center text-black font-bold shadow-[0_0_12px_rgba(124,140,255,0.25)]">
            <Cpu className="w-3.5 h-3.5" />
          </div>
          <div>
            <div className="flex items-center space-x-1.5">
              <span className="font-semibold text-xs tracking-tight text-white">REASONING AGENT</span>
              <span className="text-[9px] font-mono font-medium px-1.5 py-0.2 rounded bg-white/[0.06] text-[#7C8CFF] border border-white/[0.08]">
                v1.0
              </span>
            </div>
            <div className="text-[10px] text-slate-500 font-mono">ChromaDB • BM25 • Qwen</div>
          </div>
        </div>

        <button
          onClick={onToggleCollapse}
          title="Collapse Sidebar (⌘B)"
          className="p-1 rounded-md text-slate-500 hover:text-slate-300 hover:bg-white/[0.05] transition cursor-pointer"
        >
          <PanelLeftClose className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* New Thread Action Button */}
      <div className="px-3 pt-3 pb-1">
        <button
          onClick={() => {
            onNewChat();
            setActiveView('chat');
          }}
          className="w-full flex items-center justify-between py-2 px-3 rounded-lg bg-white/[0.05] hover:bg-white/[0.09] text-[#F1F3F7] font-medium text-xs border border-white/[0.08] shadow-subtle hover:border-white/[0.16] transition duration-150 cursor-pointer group"
        >
          <div className="flex items-center space-x-2">
            <Plus className="w-3.5 h-3.5 text-[#7C8CFF] group-hover:rotate-90 transition-transform duration-200" />
            <span>New Thread</span>
          </div>
          <kbd className="text-[9px] font-mono text-slate-400 px-1.5 py-0.5 rounded bg-black/40 border border-white/[0.06]">
            ⌘N
          </kbd>
        </button>
      </div>

      {/* Primary Navigation Items */}
      <div className="px-3 py-2 space-y-0.5">
        <button
          onClick={() => setActiveView('chat')}
          className={`w-full flex items-center space-x-2.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
            activeView === 'chat'
              ? 'bg-white/[0.08] text-white shadow-sm'
              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
          }`}
        >
          <MessageSquare className="w-3.5 h-3.5 text-[#7C8CFF]" />
          <span>Chat Workspace</span>
        </button>

        <button
          onClick={() => setActiveView('documents')}
          className={`w-full flex items-center space-x-2.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
            activeView === 'documents'
              ? 'bg-white/[0.08] text-white shadow-sm'
              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
          }`}
        >
          <Database className="w-3.5 h-3.5 text-[#35C9E8]" />
          <span>Knowledge Ingestion</span>
        </button>

        <button
          onClick={() => setActiveView('observability')}
          className={`w-full flex items-center space-x-2.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
            activeView === 'observability'
              ? 'bg-white/[0.08] text-white shadow-sm'
              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
          }`}
        >
          <Activity className="w-3.5 h-3.5 text-[#29C995]" />
          <span>Observability Analytics</span>
        </button>

        <button
          onClick={() => setActiveView('settings')}
          className={`w-full flex items-center space-x-2.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
            activeView === 'settings'
              ? 'bg-white/[0.08] text-white shadow-sm'
              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
          }`}
        >
          <Settings className="w-3.5 h-3.5 text-slate-400" />
          <span>System Architecture</span>
        </button>
      </div>

      {/* Search Filter for Conversations */}
      <div className="px-3 pt-2 pb-1">
        <div className="relative flex items-center">
          <Search className="w-3 h-3 absolute left-2.5 text-slate-500 pointer-events-none" />
          <input
            type="text"
            value={searchFilter}
            onChange={(e) => setSearchFilter(e.target.value)}
            placeholder="Search threads..."
            className="w-full bg-white/[0.03] border border-white/[0.06] rounded-md pl-7 pr-2.5 py-1 text-[11px] text-slate-200 placeholder-slate-500 focus:outline-none focus:border-[#7C8CFF]/50 font-sans"
          />
        </div>
      </div>

      {/* Grouped Threads History */}
      <div className="flex-1 overflow-y-auto px-3 py-2 space-y-3.5 border-t border-white/[0.04] mt-1">
        {conversations.length === 0 ? (
          <div className="text-center py-10 px-2">
            <p className="text-[11px] text-slate-500">No conversation threads yet.</p>
            <p className="text-[10px] text-slate-600 mt-1">Ask questions about your documents to begin.</p>
          </div>
        ) : (
          <>
            {Object.entries({
              Today: grouped.today,
              Yesterday: grouped.yesterday,
              'Previous 7 Days': grouped.lastWeek,
              Older: grouped.older,
            }).map(([label, items]) => {
              if (items.length === 0) return null;
              return (
                <div key={label} className="space-y-1">
                  <div className="text-[10px] font-mono font-medium text-slate-500 tracking-wider uppercase px-2 py-0.5">
                    {label}
                  </div>
                  <div className="space-y-0.5">
                    {items.map((conv) => {
                      const isActive = activeConversationId === conv.id && activeView === 'chat';
                      return (
                        <div
                          key={conv.id}
                          onClick={() => {
                            onSelectConversation(conv.id);
                            setActiveView('chat');
                          }}
                          className={`group relative flex items-center justify-between px-2 py-1.5 rounded-md text-xs transition cursor-pointer ${
                            isActive
                              ? 'bg-[#151A22] text-white font-medium border border-white/[0.08] shadow-sm'
                              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                          }`}
                        >
                          <div className="flex items-center space-x-2 truncate pr-4">
                            <span
                              className={`w-1 h-3 rounded-full shrink-0 ${
                                isActive ? 'bg-[#7C8CFF] shadow-[0_0_6px_#7C8CFF]' : 'bg-transparent'
                              }`}
                            />
                            <span className="truncate">{conv.title || 'Untitled Session'}</span>
                          </div>

                          <button
                            onClick={(e) => onDeleteConversation(conv.id, e)}
                            title="Delete thread"
                            className="opacity-0 group-hover:opacity-100 p-0.5 hover:text-[#F07178] text-slate-500 transition cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </>
        )}
      </div>

      {/* Backend Status Footer */}
      <div className="p-3 border-t border-white/[0.06] bg-[#0A0C10]">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <span
              className={`w-2 h-2 rounded-full block ${
                backendStatus.checking
                  ? 'bg-[#E9B65C] animate-pulse'
                  : backendStatus.ok
                  ? 'bg-[#29C995] shadow-[0_0_6px_#29C995]'
                  : 'bg-[#F07178] shadow-[0_0_6px_#F07178]'
              }`}
            />
            <span className="text-[11px] text-slate-300 font-mono">
              {backendStatus.checking
                ? 'Pinging...'
                : backendStatus.ok
                ? `127.0.0.1:8000 ${backendStatus.latency ? `(${backendStatus.latency}ms)` : ''}`
                : 'Offline'}
            </span>
          </div>

          <button
            onClick={testHealth}
            title="Refresh connection status"
            className="p-1 hover:text-slate-200 text-slate-500 transition cursor-pointer"
          >
            <RefreshCw className={`w-3 h-3 ${backendStatus.checking ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>
    </aside>
  );
}
