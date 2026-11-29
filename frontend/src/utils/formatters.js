/**
 * Utility formatters and styling helpers for Reasoning AI Agent.
 * Strict adherence to Design Tokens (Section 2.1).
 */

/**
 * Formats milliseconds into human-readable latency.
 */
export function formatLatency(ms) {
  if (ms === undefined || ms === null) return '0ms';
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

/**
 * Formats a retrieval score.
 */
export function formatScore(score) {
  if (score === undefined || score === null) return '0.0000';
  return Number(score).toFixed(4);
}

/**
 * Converts a score to a percentage clamped in [0, 100].
 */
export function formatScorePercent(score) {
  if (score === undefined || score === null) return 0;
  const num = Number(score);
  if (isNaN(num)) return 0;
  if (num <= 1.0 && num >= 0.0) {
    return Math.round(num * 100);
  }
  return Math.min(100, Math.round(num * 10));
}

/**
 * Returns badge styling and label for a planner decision.
 * Uses strict tokens:
 * - Hybrid: Blue-violet (#7C8CFF)
 * - Semantic: Cyan (#35C9E8)
 * - Keyword (BM25): Amber (#E9B65C)
 * - Greeting: Green (#29C995)
 */
export function getPlannerBadge(decision) {
  const d = (decision || '').toLowerCase();
  switch (d) {
    case 'hybrid':
      return {
        label: 'Hybrid RRF',
        pillLabel: 'Hybrid (BM25 + Dense)',
        color: 'bg-[#7C8CFF]/10 text-[#7C8CFF] border-[#7C8CFF]/30 shadow-[0_0_8px_rgba(124,140,255,0.15)]',
        dot: 'bg-[#7C8CFF]',
        badgeBg: 'bg-[#7C8CFF]/10',
        badgeText: 'text-[#7C8CFF]',
      };
    case 'semantic_search':
      return {
        label: 'Semantic Search',
        pillLabel: 'ChromaDB Dense',
        color: 'bg-[#35C9E8]/10 text-[#35C9E8] border-[#35C9E8]/30 shadow-[0_0_8px_rgba(53,201,232,0.15)]',
        dot: 'bg-[#35C9E8]',
        badgeBg: 'bg-[#35C9E8]/10',
        badgeText: 'text-[#35C9E8]',
      };
    case 'keyword_search':
      return {
        label: 'BM25 Keyword',
        pillLabel: 'Dynamic BM25',
        color: 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30 shadow-[0_0_8px_rgba(233,182,92,0.15)]',
        dot: 'bg-[#E9B65C]',
        badgeBg: 'bg-[#E9B65C]/10',
        badgeText: 'text-[#E9B65C]',
      };
    case 'greeting':
      return {
        label: 'Greeting',
        pillLabel: 'Direct Conversational',
        color: 'bg-[#29C995]/10 text-[#29C995] border-[#29C995]/30 shadow-[0_0_8px_rgba(41,201,149,0.15)]',
        dot: 'bg-[#29C995]',
        badgeBg: 'bg-[#29C995]/10',
        badgeText: 'text-[#29C995]',
      };
    default:
      return {
        label: decision || 'Standard',
        pillLabel: decision || 'Standard',
        color: 'bg-white/[0.05] text-[#A0A8B7] border-white/[0.08]',
        dot: 'bg-[#A0A8B7]',
        badgeBg: 'bg-white/[0.05]',
        badgeText: 'text-[#A0A8B7]',
      };
  }
}

/**
 * Formats byte size into human readable string.
 */
export function formatBytes(bytes) {
  if (!bytes || bytes === 0) return '0 Bytes';
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(2))} ${sizes[i]}`;
}

/**
 * Formats a date into a clean time string.
 */
export function formatTimestamp(dateInput) {
  if (!dateInput) return '';
  const date = new Date(dateInput);
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

/**
 * Groups conversations into temporal categories (Today, Yesterday, Previous 7 Days, Older).
 */
export function groupConversationsByDate(conversations) {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const yesterday = today - 86400000;
  const sevenDaysAgo = today - 7 * 86400000;

  const groups = {
    today: [],
    yesterday: [],
    lastWeek: [],
    older: [],
  };

  conversations.forEach((conv) => {
    const time = new Date(conv.updatedAt || conv.createdAt).getTime();
    if (time >= today) {
      groups.today.push(conv);
    } else if (time >= yesterday) {
      groups.yesterday.push(conv);
    } else if (time >= sevenDaysAgo) {
      groups.lastWeek.push(conv);
    } else {
      groups.older.push(conv);
    }
  });

  return groups;
}
