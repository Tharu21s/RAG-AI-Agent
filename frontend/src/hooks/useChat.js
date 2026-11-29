import { useState, useEffect, useCallback } from 'react';
import { runAgent } from '../services/api';

const STORAGE_KEY = 'reasoning_ai_conversations';

/**
 * Custom hook managing conversation sessions, message history,
 * execution details selection, and API integration.
 */
export function useChat() {
  const [conversations, setConversations] = useState(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const [activeConversationId, setActiveConversationId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selectedDetails, setSelectedDetails] = useState(null);
  const [isDetailsOpen, setIsDetailsOpen] = useState(false);

  // Synchronize conversations array to localStorage
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
    } catch (e) {
      console.warn('Failed to persist conversations to localStorage:', e);
    }
  }, [conversations]);

  // When active conversation changes, load its messages
  useEffect(() => {
    if (!activeConversationId) {
      setMessages([]);
      setSelectedDetails(null);
      return;
    }

    const current = conversations.find((c) => c.id === activeConversationId);
    if (current) {
      setMessages(current.messages || []);
      // If there are assistant messages, select the last one for the details panel
      const lastAssistant = [...(current.messages || [])].reverse().find((m) => m.role === 'assistant');
      if (lastAssistant) {
        setSelectedDetails(lastAssistant);
      }
    }
  }, [activeConversationId, conversations]);

  // Starts a brand new conversation
  const startNewChat = useCallback(() => {
    setActiveConversationId(null);
    setMessages([]);
    setError(null);
    setSelectedDetails(null);
    setIsDetailsOpen(false);
  }, []);

  // Select an existing conversation by ID
  const selectConversation = useCallback((id) => {
    setActiveConversationId(id);
    setError(null);
  }, []);

  // Delete a single conversation
  const deleteConversation = useCallback((id, e) => {
    if (e) e.stopPropagation();
    setConversations((prev) => prev.filter((c) => c.id !== id));
    setActiveConversationId((currentId) => (currentId === id ? null : currentId));
  }, []);

  // Clear all conversations
  const clearAllConversations = useCallback(() => {
    setConversations([]);
    setActiveConversationId(null);
    setMessages([]);
    setSelectedDetails(null);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {}
  }, []);

  // Send a message through the reasoning agent pipeline
  const sendMessage = useCallback(
    async (queryText) => {
      const clean = (queryText || '').trim();
      if (!clean || loading) return;

      setError(null);
      setLoading(true);

      const userMsgId = `usr_${Date.now()}`;
      const userMessage = {
        id: userMsgId,
        role: 'user',
        content: clean,
        timestamp: new Date().toISOString(),
      };

      // Optimistically show user message
      setMessages((prev) => [...prev, userMessage]);

      try {
        const response = await runAgent({
          query: clean,
          conversation_id: activeConversationId,
        });

        const newConvId = response.conversation_id;
        const assistantMsgId = `asst_${Date.now()}`;

        const assistantMessage = {
          id: assistantMsgId,
          role: 'assistant',
          content: response.generated_answer || response.best_match?.text || 'No response generated.',
          timestamp: new Date().toISOString(),
          planner_decision: response.planner_decision,
          used_fallback_tool: response.used_fallback_tool,
          best_match: response.best_match,
          trace: response.trace,
          sources: response.sources || [],
          generation: response.generation,
        };

        const updatedMessages = [...messages, userMessage, assistantMessage];
        setMessages(updatedMessages);
        setSelectedDetails(assistantMessage);
        setActiveConversationId(newConvId);

        // Update conversation list
        setConversations((prev) => {
          const existingIndex = prev.findIndex((c) => c.id === newConvId);
          const snippet = clean.length > 36 ? clean.substring(0, 36) + '...' : clean;

          if (existingIndex >= 0) {
            const updated = [...prev];
            updated[existingIndex] = {
              ...updated[existingIndex],
              messages: updatedMessages,
              updatedAt: new Date().toISOString(),
            };
            return updated;
          }

          // New conversation
          const newConv = {
            id: newConvId,
            title: snippet,
            createdAt: new Date().toISOString(),
            updatedAt: new Date().toISOString(),
            messages: updatedMessages,
          };
          return [newConv, ...prev];
        });
      } catch (err) {
        console.error('Agent execution error:', err);
        setError(err.message || 'An error occurred during agent execution.');
        // Remove optimistic user message on failure so state matches reality
        setMessages((prev) => prev.filter((m) => m.id !== userMsgId));
      } finally {
        setLoading(false);
      }
    },
    [activeConversationId, loading, messages]
  );

  return {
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
  };
}
