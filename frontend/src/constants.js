/**
 * SIGNAL - Dual-Lane Embedding Retrieval System
 * Global design tokens, lane colors, and configuration constants.
 */

export const APP_NAME = "SIGNAL";
export const APP_SUBTITLE = "DUAL-LANE RETRIEVAL SYSTEM";

export const COLORS = {
  bone: "#ECE8DF",
  paper: "#F7F4EE",
  ink: "#0E0E10",
  orange: "#FF4A1C", // BM25 lane (fills & large display only)
  cobalt: "#2A3BFF", // Dense lane
  graphite: "#6B675F", // Secondary text
};

export const LANES = {
  bm25: {
    name: "BM25",
    label: "Lexical Sparse",
    color: COLORS.orange,
    textColor: COLORS.ink, // Contrast-safe ink text over orange fill
    tagBg: COLORS.orange,
  },
  dense: {
    name: "MiniLM Dense",
    label: "ChromaDB Vector",
    color: COLORS.cobalt,
    textColor: "#FFFFFF", // High contrast white text over cobalt fill
    tagBg: COLORS.cobalt,
  },
  fusion: {
    name: "RRF Consensus",
    label: "Reciprocal Rank Fusion (k=60)",
    color: COLORS.ink,
    textColor: COLORS.paper,
    tagBg: COLORS.ink,
  },
};

export const MOTION = {
  easing: "power3.out",
  expo: "expo.out",
  durationFast: 0.4,
  durationMedium: 0.65,
  durationSlow: 0.9,
};
