import React, { useState, useEffect } from 'react';
import { Sidebar } from './components/Sidebar';
import { TopNav } from './components/TopNav';
import { ChatInterface } from './components/ChatInterface';
import { DocumentsView } from './components/DocumentsView';
import { ObservabilityView } from './components/ObservabilityView';
import { SettingsView } from './components/SettingsView';
import { ExecutionDetails } from './components/ExecutionDetails';
import { SourceInspectorModal } from './components/SourceInspectorModal';
import { useChat } from './hooks/useChat';
import { checkHealth } from './services/api';

export function App() {
  const [activeView, setActiveView] = useState('chat');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [selectedSource, setSelectedSource] = useState(null);
  const [backendConnected, setBackendConnected] = useState(false);

  const {
    conversations,
    activeConversationId,
    messages,
    loading,
    error,
    selectedDetails,
    isDetailsOpen,
    setIsDetailsOpen,
    setSelectedDetails,
    startNewChat,
    selectConversation,
    deleteConversation,
    clearAllConversations,
    sendMessage,
  } = useChat();

  // Test backend connectivity periodically
  useEffect(() => {
    let mounted = true;
    const testPing = async () => {
      try {
        const res = await checkHealth();
        if (mounted) setBackendConnected(res.status === 'ok');
      } catch {
        if (mounted) setBackendConnected(false);
      }
    };

    testPing();
    const interval = setInterval(testPing, 20000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  // Global Keyboard shortcuts:
  // ⌘B / Ctrl+B: Toggle Sidebar
  // ⌘N / Ctrl+N: New Chat Thread
  // ⌘D / Ctrl+D: Toggle Execution Details Drawer
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setSidebarCollapsed((prev) => !prev);
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        startNewChat();
        setActiveView('chat');
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'd') {
        e.preventDefault();
        setIsDetailsOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [startNewChat, setIsDetailsOpen]);

  const handleInspectTrace = (message) => {
    setSelectedDetails(message);
    setIsDetailsOpen(true);
  };

  const handleToggleDetails = () => {
    setIsDetailsOpen((prev) => !prev);
  };

  // Find latest assistant message with trace for full observability view fallback
  const latestAssistantMessage = messages.length > 0
    ? [...messages].reverse().find((m) => m.role === 'assistant')
    : null;
  const activeObservabilityData = selectedDetails || latestAssistantMessage;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#08090C] text-[#F1F3F7] font-sans selection:bg-[#7C8CFF]/30 selection:text-white">
      {/* Region A: Left Collapsible Technical Navigation Rail */}
      <Sidebar
        activeView={activeView}
        setActiveView={setActiveView}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onSelectConversation={selectConversation}
        onNewChat={startNewChat}
        onDeleteConversation={deleteConversation}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((prev) => !prev)}
      />

      {/* Region B & C: Main Application Area with Unified Top Navigation */}
      <div className="flex-1 flex flex-col h-screen overflow-hidden relative">
        {/* Unified Top Navigation Header */}
        <TopNav
          activeView={activeView}
          activeConversationId={activeConversationId}
          isDetailsOpen={isDetailsOpen}
          onToggleDetails={handleToggleDetails}
          onNewChat={() => {
            startNewChat();
            setActiveView('chat');
          }}
          backendConnected={backendConnected}
        />

        {/* Central Workspace Router */}
        <div className="flex-1 flex overflow-hidden relative">
          {activeView === 'chat' && (
            <ChatInterface
              messages={messages}
              loading={loading}
              error={error}
              activeConversationId={activeConversationId}
              isDetailsOpen={isDetailsOpen}
              onToggleDetails={handleToggleDetails}
              onInspectTrace={handleInspectTrace}
              onInspectSource={(src) => setSelectedSource(src)}
              onSendMessage={sendMessage}
              onNewChat={startNewChat}
            />
          )}

          {activeView === 'documents' && <DocumentsView />}

          {activeView === 'observability' && (
            <ObservabilityView
              details={activeObservabilityData}
              conversations={conversations}
              onSelectDetails={(details) => setSelectedDetails(details)}
            />
          )}

          {activeView === 'settings' && (
            <SettingsView
              onClearConversations={clearAllConversations}
              conversationCount={conversations.length}
            />
          )}

          {/* Region C: Contextual Diagnostics Drawer (Collapsible Right Panel) */}
          <ExecutionDetails
            details={selectedDetails}
            isOpen={isDetailsOpen && activeView === 'chat'}
            onClose={() => setIsDetailsOpen(false)}
          />
        </div>
      </div>

      {/* Knowledge Source Citation Inspector Modal */}
      <SourceInspectorModal
        source={selectedSource}
        isOpen={Boolean(selectedSource)}
        onClose={() => setSelectedSource(null)}
      />
    </div>
  );
}

export default App;
