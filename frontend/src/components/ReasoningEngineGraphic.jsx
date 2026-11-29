import React, { useState } from 'react';
import {
  Cpu,
  Database,
  Layers,
  Sparkles,
  Info,
  CheckCircle2,
  Sliders,
  FileText,
  GitBranch,
} from 'lucide-react';

const STAGES = {
  query: {
    id: 'query',
    name: 'Query Ingestion',
    badge: 'INPUT LAYER',
    subtitle: 'Text sanitization & contextual pronoun analysis',
    description:
      'Normalizes incoming query, verifies length bounds, checks for simple greetings to short-circuit, and inspects multi-turn history for elliptical pronouns (it, they, that) needing standalone rewriting.',
    specs: ['Max 4,000 characters', 'Pronoun antecedent resolution', 'Greeting pattern detection'],
  },
  planner: {
    id: 'planner',
    name: 'Intent & Section Planner',
    badge: 'DECISION ENGINE',
    subtitle: 'Strategy routing & section target mapping',
    description:
      'Inspects query structure, word count, and canonical document section terms (PROJECTS, TECHNICAL SKILLS, EDUCATION, CERTIFICATIONS) to determine optimal retrieval strategy: hybrid, semantic, keyword, or greeting.',
    specs: ['Word count heuristics', 'Section target keyword map', 'Dual strategy selection'],
  },
  chromadb: {
    id: 'chromadb',
    name: 'ChromaDB Dense Retrieval',
    badge: 'VECTOR STORAGE',
    subtitle: '384-dimensional cosine similarity search',
    description:
      'Generates dense semantic vector embeddings via SentenceTransformers (all-MiniLM-L6-v2) and performs nearest-neighbor search across chunked document embeddings stored in persistent ChromaDB.',
    specs: ['all-MiniLM-L6-v2 model', 'Persistent on-disk collection', 'Cosine similarity metric'],
  },
  bm25: {
    id: 'bm25',
    name: 'Rank-BM25 Lexical Retrieval',
    badge: 'LEXICAL ENGINE',
    subtitle: 'Exact token-frequency inverse document scoring',
    description:
      'Performs in-memory lexical keyword search across structure-aware document tokens using dynamic BM25Okapi indexing, capturing exact project titles, technology names, and specific acronyms.',
    specs: ['Dynamic in-memory index', 'Structure-aware chunk synchronization', 'BM25Okapi algorithm'],
  },
  rrf: {
    id: 'rrf',
    name: 'Reciprocal Rank Fusion (RRF)',
    badge: 'CONSENSUS & RANKING',
    subtitle: 'Mathematical fusion with constant k=60',
    description:
      'Fuses ranked candidate lists from BM25 and ChromaDB using Reciprocal Rank Fusion: score = sum(1 / (k + rank)). Applies section-aware candidate prioritization to elevate target section matches.',
    specs: ['Constant k=60', 'Dual-retriever consensus validation', 'Score threshold: 0.40'],
  },
  qwen: {
    id: 'qwen',
    name: 'Ollama Qwen 3.5 Synthesis',
    badge: 'LOCAL GENERATION',
    subtitle: 'Grounded factual answer synthesis with citations',
    description:
      'Sends retrieved, relevant context chunks and user question to local Ollama (qwen3.5:4b) with strict grounding instructions, disabling chain-of-thought tags and ensuring factual source attribution.',
    specs: ['Model: qwen3.5:4b', 'temperature=0.2 • num_predict=300', 'think=false parameter'],
  },
};

export function ReasoningEngineGraphic() {
  const [selectedStage, setSelectedStage] = useState('rrf');

  const stage = STAGES[selectedStage] || STAGES.rrf;

  return (
    <div className="w-full max-w-2xl mx-auto my-6 p-5 rounded-2xl bg-[#0D1015] border border-white/[0.075] shadow-elevated select-none">
      {/* SVG Pipeline Graph */}
      <div className="relative py-2">
        <svg
          viewBox="0 0 540 180"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          className="w-full h-auto"
        >
          <defs>
            <linearGradient id="line-cyan" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#7C8CFF" stopOpacity="0.5" />
              <stop offset="100%" stopColor="#35C9E8" stopOpacity="0.85" />
            </linearGradient>

            <linearGradient id="line-amber" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#7C8CFF" stopOpacity="0.5" />
              <stop offset="100%" stopColor="#E9B65C" stopOpacity="0.85" />
            </linearGradient>

            <linearGradient id="line-rrf" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#35C9E8" stopOpacity="0.85" />
              <stop offset="50%" stopColor="#7C8CFF" stopOpacity="1" />
              <stop offset="100%" stopColor="#7C8CFF" stopOpacity="0.9" />
            </linearGradient>
          </defs>

          {/* Connection Lines */}
          <path
            d="M 85 90 L 145 90"
            stroke="rgba(255, 255, 255, 0.2)"
            strokeWidth="1.5"
            strokeDasharray="4 3"
          />

          {/* Planner -> Dense */}
          <path
            d="M 205 90 C 225 90, 225 45, 250 45"
            stroke="url(#line-cyan)"
            strokeWidth="1.5"
          />

          {/* Planner -> BM25 */}
          <path
            d="M 205 90 C 225 90, 225 135, 250 135"
            stroke="url(#line-amber)"
            strokeWidth="1.5"
          />

          {/* Dense -> RRF */}
          <path
            d="M 330 45 C 355 45, 355 90, 380 90"
            stroke="url(#line-cyan)"
            strokeWidth="1.5"
          />

          {/* BM25 -> RRF */}
          <path
            d="M 330 135 C 355 135, 355 90, 380 90"
            stroke="url(#line-amber)"
            strokeWidth="1.5"
          />

          {/* RRF -> Qwen */}
          <path
            d="M 435 90 L 465 90"
            stroke="url(#line-rrf)"
            strokeWidth="2"
          />

          {/* Animated Signal Pulses */}
          <circle r="2.5" fill="#35C9E8">
            <animateMotion
              path="M 85 90 L 145 90 M 205 90 C 225 90, 225 45, 250 45 M 330 45 C 355 45, 355 90, 380 90 M 435 90 L 465 90"
              dur="4s"
              repeatCount="indefinite"
            />
          </circle>

          <circle r="2.5" fill="#E9B65C">
            <animateMotion
              path="M 205 90 C 225 90, 225 135, 250 135 M 330 135 C 355 135, 355 90, 380 90"
              dur="4s"
              repeatCount="indefinite"
            />
          </circle>

          {/* 1. QUERY NODE */}
          <g
            transform="translate(15, 68)"
            onClick={() => setSelectedStage('query')}
            className="cursor-pointer group"
          >
            <rect
              width="70"
              height="44"
              rx="8"
              fill={selectedStage === 'query' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'query' ? '#7C8CFF' : 'rgba(255, 255, 255, 0.12)'}
              strokeWidth={selectedStage === 'query' ? '1.5' : '1'}
              className="transition-colors"
            />
            <text x="35" y="20" textAnchor="middle" fill="#A0A8B7" fontSize="9" fontWeight="600">
              QUERY
            </text>
            <text x="35" y="33" textAnchor="middle" fill="#F1F3F7" fontSize="10" fontFamily="monospace">
              Input
            </text>
          </g>

          {/* 2. PLANNER NODE */}
          <g
            transform="translate(145, 68)"
            onClick={() => setSelectedStage('planner')}
            className="cursor-pointer group"
          >
            <rect
              width="70"
              height="44"
              rx="8"
              fill={selectedStage === 'planner' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'planner' ? '#7C8CFF' : 'rgba(124, 140, 255, 0.4)'}
              strokeWidth={selectedStage === 'planner' ? '1.5' : '1'}
              className="transition-colors"
            />
            <text x="35" y="20" textAnchor="middle" fill="#7C8CFF" fontSize="9" fontWeight="600">
              PLANNER
            </text>
            <text x="35" y="33" textAnchor="middle" fill="#F1F3F7" fontSize="10" fontFamily="monospace">
              Routing
            </text>
          </g>

          {/* 3A. CHROMADB DENSE NODE */}
          <g
            transform="translate(250, 23)"
            onClick={() => setSelectedStage('chromadb')}
            className="cursor-pointer group"
          >
            <rect
              width="80"
              height="44"
              rx="8"
              fill={selectedStage === 'chromadb' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'chromadb' ? '#35C9E8' : 'rgba(53, 201, 232, 0.45)'}
              strokeWidth={selectedStage === 'chromadb' ? '1.5' : '1'}
              className="transition-colors"
            />
            <text x="40" y="20" textAnchor="middle" fill="#35C9E8" fontSize="9" fontWeight="600">
              CHROMADB
            </text>
            <text x="40" y="33" textAnchor="middle" fill="#E0F2FE" fontSize="9" fontFamily="monospace">
              Dense MiniLM
            </text>
          </g>

          {/* 3B. RANK-BM25 LEXICAL NODE */}
          <g
            transform="translate(250, 113)"
            onClick={() => setSelectedStage('bm25')}
            className="cursor-pointer group"
          >
            <rect
              width="80"
              height="44"
              rx="8"
              fill={selectedStage === 'bm25' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'bm25' ? '#E9B65C' : 'rgba(233, 182, 92, 0.45)'}
              strokeWidth={selectedStage === 'bm25' ? '1.5' : '1'}
              className="transition-colors"
            />
            <text x="40" y="20" textAnchor="middle" fill="#E9B65C" fontSize="9" fontWeight="600">
              RANK-BM25
            </text>
            <text x="40" y="33" textAnchor="middle" fill="#FEF3C7" fontSize="9" fontFamily="monospace">
              Token Lexical
            </text>
          </g>

          {/* 4. RRF FUSION NODE */}
          <g
            transform="translate(380, 68)"
            onClick={() => setSelectedStage('rrf')}
            className="cursor-pointer group"
          >
            <rect
              width="65"
              height="44"
              rx="8"
              fill={selectedStage === 'rrf' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'rrf' ? '#7C8CFF' : 'rgba(124, 140, 255, 0.6)'}
              strokeWidth={selectedStage === 'rrf' ? '1.5' : '1'}
              className="transition-colors"
            />
            <text x="32" y="20" textAnchor="middle" fill="#7C8CFF" fontSize="9" fontWeight="600">
              RRF
            </text>
            <text x="32" y="33" textAnchor="middle" fill="#F1F3F7" fontSize="10" fontFamily="monospace">
              k=60 Fusion
            </text>
          </g>

          {/* 5. QWEN LLM NODE */}
          <g
            transform="translate(465, 65)"
            onClick={() => setSelectedStage('qwen')}
            className="cursor-pointer group"
          >
            <rect
              width="65"
              height="50"
              rx="9"
              fill={selectedStage === 'qwen' ? '#1A202A' : '#11151C'}
              stroke={selectedStage === 'qwen' ? '#7C8CFF' : 'rgba(124, 140, 255, 0.5)'}
              strokeWidth={selectedStage === 'qwen' ? '1.8' : '1.2'}
              className="transition-colors"
            />
            <circle cx="32" cy="18" r="3.5" fill="#7C8CFF" />
            <text x="32" y="33" textAnchor="middle" fill="#FFFFFF" fontSize="10" fontWeight="700">
              QWEN 3.5
            </text>
            <text x="32" y="44" textAnchor="middle" fill="#C7D2FE" fontSize="8" fontFamily="monospace">
              Local LLM
            </text>
          </g>
        </svg>
      </div>

      {/* Interactive Detail Inspector for Selected Node */}
      <div className="mt-3 pt-3 border-t border-white/[0.06] bg-[#11151C]/90 rounded-xl p-3.5 border border-white/[0.05]">
        <div className="flex items-center justify-between mb-1.5">
          <div className="flex items-center space-x-2">
            <span className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded bg-[#7C8CFF]/10 text-[#7C8CFF] border border-[#7C8CFF]/20">
              {stage.badge}
            </span>
            <h4 className="text-xs font-semibold text-white">{stage.name}</h4>
          </div>
          <span className="text-[10px] text-slate-500 font-mono">Click any node to inspect</span>
        </div>

        <p className="text-[11px] text-slate-300 leading-relaxed mt-1">
          {stage.description}
        </p>

        <div className="mt-2.5 pt-2 border-t border-white/[0.04] flex flex-wrap gap-2 text-[10px] font-mono text-slate-400">
          {stage.specs.map((spec, i) => (
            <span key={i} className="bg-white/[0.04] px-2 py-0.5 rounded text-slate-300 border border-white/[0.06]">
              • {spec}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
