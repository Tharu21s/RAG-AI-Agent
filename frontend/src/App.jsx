import React, { useState, useEffect, useRef } from 'react';
import {
  Routes,
  Route,
  useNavigate,
  useLocation,
  useParams,
  useNavigationType,
  Link,
} from 'react-router-dom';
import { SignalTopNav } from './components/SignalTopNav';
import { SignalMenuOverlay } from './components/SignalMenuOverlay';
import { SignalCursor } from './components/SignalCursor';
import { SignalLoader } from './components/SignalLoader';
import { SignalAskView } from './components/SignalAskView';
import { SignalAnswerView } from './components/SignalAnswerView';
import { DocumentsView } from './components/DocumentsView';
import { ObservabilityView } from './components/ObservabilityView';
import { SettingsView } from './components/SettingsView';
import { NotFoundView } from './components/NotFoundView';
import { useChat } from './hooks/useChat';

/**
 * RouteManager handles:
 * - document.title updates
 * - moving focus to the page's main heading for keyboard/screen readers
 * - scroll position restoration on Back and scrolling to top on new pages
 */
function RouteManager({ title }) {
  const location = useLocation();
  const navType = useNavigationType();
  const scrollPositions = useRef(new Map());

  // Update document.title
  useEffect(() => {
    document.title = title ? `${title} | SIGNAL` : 'SIGNAL';
  }, [title]);

  // Move focus to main heading
  useEffect(() => {
    const h1 = document.querySelector('h1');
    if (h1) {
      h1.setAttribute('tabIndex', '-1');
      h1.focus({ preventScroll: true });
    }
  }, [location.pathname]);

  // Track and restore scroll position
  useEffect(() => {
    const handleScroll = () => {
      scrollPositions.current.set(location.key, window.scrollY);
    };
    window.addEventListener('scroll', handleScroll, { passive: true });
    return () => window.removeEventListener('scroll', handleScroll);
  }, [location.key]);

  useEffect(() => {
    if (navType === 'POP') {
      const savedY = scrollPositions.current.get(location.key) || 0;
      window.scrollTo(0, savedY);
    } else {
      window.scrollTo(0, 0);
    }
  }, [location.pathname, location.key, navType]);

  return null;
}

/**
 * Route Component: /c/:threadId
 * If thread does not exist, redirects to / with a short notice.
 */
function ConversationRoute({
  conversations,
  sendMessage,
  loading,
  setSelectedDetails,
}) {
  const { threadId } = useParams();
  const navigate = useNavigate();

  const conversation = conversations.find((c) => c.id === threadId);

  useEffect(() => {
    if (!conversation && !loading) {
      navigate('/', {
        replace: true,
        state: { notice: 'Conversation not found' },
      });
    }
  }, [conversation, loading, navigate]);

  if (!conversation) {
    return null;
  }

  const title = conversation.title || 'Conversation';

  return (
    <>
      <RouteManager title={title} />
      <SignalAnswerView
        conversation={conversation}
        onSendMessage={(q) => sendMessage(q, threadId)}
        onNavigateTrace={(msg) => {
          setSelectedDetails(msg);
          navigate('/trace');
        }}
        isSearching={loading}
      />
    </>
  );
}

export function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();

  const {
    conversations,
    loading,
    selectedDetails,
    setSelectedDetails,
    startNewChat,
    deleteConversation,
    clearAllConversations,
    sendMessage,
  } = useChat();

  // Handle menu overlay and back button (Rule #4)
  const openMenu = () => {
    setMenuOpen(true);
    window.history.pushState({ menu: true }, '');
  };

  const handleCloseMenu = (fromPopState = false) => {
    setMenuOpen(false);
    if (!fromPopState && window.history.state?.menu) {
      window.history.back();
    }
  };

  const handleNavigateFromMenu = (path) => {
    setMenuOpen(false);
    if (location.pathname === path) {
      if (window.history.state?.menu) {
        window.history.back();
      }
    } else {
      if (window.history.state?.menu) {
        navigate(path, { replace: true });
      } else {
        navigate(path);
      }
    }
  };

  useEffect(() => {
    const handlePopState = () => {
      if (menuOpen) {
        handleCloseMenu(true);
      }
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, [menuOpen]);

  // Global Keyboard shortcuts: ⌘N / Ctrl+N for new query
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'n') {
        e.preventDefault();
        startNewChat();
        if (menuOpen) {
          handleNavigateFromMenu('/');
        } else {
          navigate('/');
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [startNewChat, navigate, menuOpen, location.pathname]);

  // Handle new conversation submit from / (Rule #2)
  const handleAskSubmit = async (queryText) => {
    const newConvId = await sendMessage(queryText, null);
    if (newConvId) {
      navigate(`/c/${newConvId}`);
    }
  };

  return (
    <div className="min-h-screen w-screen bg-[#ECE8DF] text-[#0E0E10] font-sans antialiased overflow-x-hidden selection:bg-[#FF4A1C] selection:text-[#0E0E10]">
      {/* Motion System: Custom Snap Cursor */}
      <SignalCursor />

      {/* Motion System: 1.1s Counter Wipe Loader (Skipped if already seen) */}
      <SignalLoader />

      {/* Top Bar: Wordmark Left, MENU Right */}
      <SignalTopNav
        onOpenMenu={openMenu}
        onNewChat={() => {
          startNewChat();
          if (menuOpen) {
            handleNavigateFromMenu('/');
          } else {
            navigate('/');
          }
        }}
      />

      {/* Full-Screen Menu Overlay */}
      <SignalMenuOverlay
        isOpen={menuOpen}
        onClose={() => handleCloseMenu(false)}
        onNavigate={handleNavigateFromMenu}
        conversations={conversations}
        onDeleteConversation={deleteConversation}
      />

      {/* Temporary Notice if redirected */}
      {location.state?.notice && (
        <div className="fixed top-20 right-6 z-50 p-4 bg-[#F7F4EE] border-2 border-[#0E0E10] shadow-xl text-sm font-sans text-[#0E0E10] flex items-center space-x-3">
          <span className="w-2 h-2 rounded-full bg-[#FF4A1C]" />
          <span>{location.state.notice}</span>
        </div>
      )}

      {/* Main Content Router */}
      <main className="pt-16 min-h-[calc(100vh-4rem)] relative">
        <Routes>
          {/* Ask (Empty Start Screen) */}
          <Route
            path="/"
            element={
              <>
                <RouteManager title="Ask" />
                <SignalAskView
                  onSubmitQuery={handleAskSubmit}
                  isSearching={loading}
                />
              </>
            }
          />

          {/* Conversation (All its turns) */}
          <Route
            path="/c/:threadId"
            element={
              <ConversationRoute
                conversations={conversations}
                sendMessage={sendMessage}
                loading={loading}
                setSelectedDetails={setSelectedDetails}
              />
            }
          />

          {/* Archive */}
          <Route
            path="/archive"
            element={
              <>
                <RouteManager title="Archive" />
                <div className="p-6 md:p-12 max-w-7xl mx-auto">
                  <DocumentsView />
                </div>
              </>
            }
          />

          {/* Trace */}
          <Route
            path="/trace"
            element={
              <>
                <RouteManager title="Trace" />
                <ObservabilityView
                  details={selectedDetails}
                  conversations={conversations}
                  onSelectDetails={(d) => setSelectedDetails(d)}
                  onNavigateAsk={() => navigate('/')}
                />
              </>
            }
          />

          {/* About */}
          <Route
            path="/about"
            element={
              <>
                <RouteManager title="About" />
                <div className="p-6 md:p-12 max-w-7xl mx-auto">
                  <SettingsView
                    onClearConversations={clearAllConversations}
                    conversationCount={conversations.length}
                  />
                </div>
              </>
            }
          />

          {/* 404 Page Not Found */}
          <Route
            path="*"
            element={
              <>
                <RouteManager title="Page Not Found" />
                <NotFoundView />
              </>
            }
          />
        </Routes>
      </main>
    </div>
  );
}

export default App;
