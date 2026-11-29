import React, { useState, useEffect } from 'react';
import {
  Upload,
  FileText,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  Database,
  FileCheck,
  ShieldCheck,
  ArrowRight,
  HardDrive,
  Hash,
  Copy,
  Check,
  Layers,
  Sparkles,
  Search,
  Trash2,
} from 'lucide-react';
import { uploadDocument, reindexDocument, getDocuments, deleteDocument } from '../services/api';
import { formatBytes } from '../utils/formatters';

export function DocumentsView() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [reindexMode, setReindexMode] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadError, setUploadError] = useState(null);

  const [manualDocId, setManualDocId] = useState('');
  const [reindexing, setReindexing] = useState(false);
  const [reindexResult, setReindexResult] = useState(null);
  const [reindexError, setReindexError] = useState(null);

  const [copiedId, setCopiedId] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [tableFilter, setTableFilter] = useState('');
  const [loadingDocs, setLoadingDocs] = useState(false);

  const [ingestionHistory, setIngestionHistory] = useState([]);

  // Fetch all persistent documents from backend ChromaDB on mount
  const fetchDocuments = async () => {
    setLoadingDocs(true);
    try {
      const res = await getDocuments();
      if (res && res.documents) {
        setIngestionHistory(res.documents);
      }
    } catch (err) {
      console.warn('Could not load documents from backend:', err);
    } finally {
      setLoadingDocs(false);
    }
  };

  useEffect(() => {
    fetchDocuments();
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setUploadResult(null);
      setUploadError(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragOver(true);
  };

  const handleDragLeave = () => {
    setIsDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setUploadResult(null);
      setUploadError(null);
    }
  };

  const handleUpload = async (e) => {
    if (e) e.preventDefault();
    if (!selectedFile || uploading) return;

    setUploading(true);
    setUploadResult(null);
    setUploadError(null);

    try {
      const res = await uploadDocument(selectedFile, { reindex: reindexMode });
      setUploadResult(res);
      setSelectedFile(null);
      await fetchDocuments();
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleManualReindex = async (docIdToReindex) => {
    const targetId = (docIdToReindex || manualDocId).trim();
    if (!targetId || reindexing) return;

    setReindexing(true);
    setReindexResult(null);
    setReindexError(null);

    try {
      const res = await reindexDocument(targetId);
      setReindexResult(res);
      setManualDocId('');
      await fetchDocuments();
    } catch (err) {
      setReindexError(err.message);
    } finally {
      setReindexing(false);
    }
  };

  const handleDeleteDoc = async (docId, filename) => {
    if (!window.confirm(`Are you sure you want to delete '${filename || docId}' from the knowledge base?`)) {
      return;
    }
    try {
      await deleteDocument(docId);
      await fetchDocuments();
    } catch (err) {
      alert(`Delete failed: ${err.message}`);
    }
  };

  const handleCopyDocId = (id) => {
    navigator.clipboard.writeText(id);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  const filteredHistory = ingestionHistory.filter(
    (item) =>
      (item.filename || '').toLowerCase().includes(tableFilter.toLowerCase()) ||
      (item.document_id || '').toLowerCase().includes(tableFilter.toLowerCase())
  );

  return (
    <div className="flex-1 flex flex-col h-full bg-[#08090C] bg-grid-technical overflow-y-auto select-none">
      <div className="p-6 md:p-8 max-w-5xl mx-auto w-full space-y-6">
        {/* Page Hero Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-2 border-b border-white/[0.06]">
          <div>
            <div className="inline-flex items-center space-x-2 px-2.5 py-0.5 rounded-full bg-white/[0.04] border border-white/[0.08] text-[10px] font-mono text-[#35C9E8] mb-1.5">
              <Database className="w-3 h-3 text-[#35C9E8]" />
              <span>ChromaDB Vector Store & Rank-BM25</span>
            </div>
            <h2 className="text-xl font-bold text-white tracking-tight">
              Knowledge Base & Document Ingestion
            </h2>
            <p className="text-xs text-slate-400 font-mono mt-0.5">
              Upload documents to build persistent dual-index embeddings with structure-aware chunking.
            </p>
          </div>

          <div className="flex items-center space-x-2 font-mono text-xs">
            <button
              onClick={fetchDocuments}
              className="px-3 py-1 rounded-lg bg-[#0D1015] border border-white/[0.07] text-slate-300 hover:text-white flex items-center space-x-2 shadow-subtle cursor-pointer transition"
              title="Refresh catalog from backend"
            >
              <RefreshCw className={`w-3.5 h-3.5 text-[#35C9E8] ${loadingDocs ? 'animate-spin' : ''}`} />
              <span>{ingestionHistory.length} Document(s) Indexed</span>
            </button>
          </div>
        </div>

        {/* Architecture Spec Cards */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle flex items-center space-x-3.5">
            <div className="w-9 h-9 rounded-lg bg-[#35C9E8]/10 border border-[#35C9E8]/20 text-[#35C9E8] flex items-center justify-center shrink-0">
              <Database className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono text-slate-500 uppercase tracking-wider">Vector Store</div>
              <div className="text-xs font-semibold text-white">ChromaDB Persistent</div>
              <div className="text-[10px] font-mono text-slate-400">all-MiniLM-L6-v2 (384-d)</div>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle flex items-center space-x-3.5">
            <div className="w-9 h-9 rounded-lg bg-[#E9B65C]/10 border border-[#E9B65C]/20 text-[#E9B65C] flex items-center justify-center shrink-0">
              <Layers className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono text-slate-500 uppercase tracking-wider">Lexical Engine</div>
              <div className="text-xs font-semibold text-white">Rank-BM25 Inverted Index</div>
              <div className="text-[10px] font-mono text-slate-400">Structure-aware chunk tokenization</div>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#0D1015] border border-white/[0.07] shadow-subtle flex items-center space-x-3.5">
            <div className="w-9 h-9 rounded-lg bg-[#7C8CFF]/10 border border-[#7C8CFF]/20 text-[#7C8CFF] flex items-center justify-center shrink-0">
              <ShieldCheck className="w-4 h-4" />
            </div>
            <div>
              <div className="text-[10px] font-mono text-slate-500 uppercase tracking-wider">Content Integrity</div>
              <div className="text-xs font-semibold text-white">SHA-256 Content Hash</div>
              <div className="text-[10px] font-mono text-slate-400">Deduplicated deterministic ID</div>
            </div>
          </div>
        </div>

        {/* Drag & Drop Ingestion Card */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-6 shadow-elevated">
          <div className="flex items-center justify-between mb-4 border-b border-white/[0.05] pb-3">
            <div className="flex items-center space-x-2.5">
              <div className="w-7 h-7 rounded-lg bg-[#7C8CFF]/10 border border-[#7C8CFF]/20 text-[#7C8CFF] flex items-center justify-center">
                <Upload className="w-3.5 h-3.5" />
              </div>
              <div>
                <h3 className="font-semibold text-xs tracking-tight text-white uppercase">
                  Ingest PDF or TXT Document
                </h3>
                <p className="text-[11px] text-slate-400 font-mono">
                  Extracts text, preserves section headings, and updates vector + BM25 indices simultaneously.
                </p>
              </div>
            </div>

            <div className="flex items-center space-x-1.5 font-mono text-[9px]">
              <span className="px-2 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] text-slate-300">
                .PDF
              </span>
              <span className="px-2 py-0.5 rounded bg-white/[0.05] border border-white/[0.08] text-slate-300">
                .TXT
              </span>
              <span className="text-slate-500">Max 10MB</span>
            </div>
          </div>

          <form onSubmit={handleUpload} className="space-y-4">
            {/* Dropzone */}
            <div
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={`border border-dashed rounded-xl p-8 text-center transition-all duration-200 cursor-pointer relative ${
                isDragOver
                  ? 'border-[#7C8CFF] bg-[#7C8CFF]/5 shadow-[0_0_20px_rgba(124,140,255,0.15)]'
                  : 'border-white/[0.12] hover:border-white/[0.25] bg-[#08090C]'
              }`}
            >
              <input
                type="file"
                accept=".pdf,.txt"
                onChange={handleFileChange}
                className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              />

              <FileText className="w-8 h-8 text-slate-500 mx-auto mb-2.5" />

              {selectedFile ? (
                <div>
                  <div className="font-semibold text-xs text-[#7C8CFF] font-mono">{selectedFile.name}</div>
                  <div className="text-[10px] text-slate-400 font-mono mt-0.5">
                    {formatBytes(selectedFile.size)} • Ready for indexing
                  </div>
                </div>
              ) : (
                <div>
                  <div className="text-xs text-slate-200 font-medium">
                    Click to browse or drag file into dropzone
                  </div>
                  <div className="text-[10px] text-slate-500 font-mono mt-1">
                    Automatic page number extraction, section parsing, and dense vector generation
                  </div>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 pt-1">
              <label className="flex items-center space-x-2 text-xs text-slate-300 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={reindexMode}
                  onChange={(e) => setReindexMode(e.target.checked)}
                  className="rounded bg-white/[0.05] border-white/[0.15] text-[#7C8CFF] focus:ring-[#7C8CFF] w-4 h-4 cursor-pointer"
                />
                <span className="text-[11px] text-slate-300">
                  Force re-index (<span className="text-slate-500 font-mono">overwrite existing chunks if content hash exists</span>)
                </span>
              </label>

              <button
                type="submit"
                disabled={!selectedFile || uploading}
                className={`flex items-center space-x-2 px-4 py-2 rounded-xl text-xs font-semibold transition cursor-pointer ${
                  selectedFile && !uploading
                    ? 'bg-[#7C8CFF] hover:bg-[#6878F5] text-black shadow-lg shadow-[#7C8CFF]/20'
                    : 'bg-white/[0.04] text-slate-500 border border-white/[0.05] cursor-not-allowed'
                }`}
              >
                {uploading ? (
                  <>
                    <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    <span className="font-mono">Processing & Indexing...</span>
                  </>
                ) : (
                  <>
                    <Upload className="w-3.5 h-3.5" />
                    <span>Upload & Ingest Document</span>
                  </>
                )}
              </button>
            </div>
          </form>

          {/* Success Result Alert */}
          {uploadResult && (
            <div className="mt-4 p-3.5 rounded-xl bg-[#29C995]/10 border border-[#29C995]/30 text-[#29C995] text-xs space-y-1">
              <div className="flex items-center space-x-2 font-semibold">
                <CheckCircle2 className="w-4 h-4 text-[#29C995]" />
                <span>Ingestion Status: {uploadResult.status}</span>
              </div>
              <p className="text-[11px] text-slate-200">{uploadResult.message}</p>
              <div className="font-mono text-[10px] text-slate-400 pt-1 flex items-center space-x-3">
                <span>Doc ID: {uploadResult.document_id}</span>
                <span>•</span>
                <span>Chunks Created: {uploadResult.chunks_created}</span>
              </div>
            </div>
          )}

          {/* Error Alert */}
          {uploadError && (
            <div className="mt-4 p-3.5 rounded-xl bg-[#F07178]/10 border border-[#F07178]/30 text-[#F07178] text-xs flex items-center space-x-2.5">
              <AlertCircle className="w-4 h-4 text-[#F07178] shrink-0" />
              <span>{uploadError}</span>
            </div>
          )}
        </div>

        {/* Manual Re-index Console */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-5 shadow-elevated">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center space-x-2">
              <RefreshCw className="w-3.5 h-3.5 text-[#7C8CFF]" />
              <h3 className="font-semibold text-xs tracking-tight text-white uppercase">
                Re-index by Document Identifier
              </h3>
            </div>
            <span className="text-[10px] font-mono text-slate-500">POST /api/documents/reindex</span>
          </div>

          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              value={manualDocId}
              onChange={(e) => setManualDocId(e.target.value)}
              placeholder="Enter document_id (e.g., doc_resume_default)"
              className="flex-1 bg-[#08090C] border border-white/[0.08] rounded-xl px-3.5 py-2 text-xs text-slate-200 placeholder-slate-500 font-mono focus:outline-none focus:border-[#7C8CFF]/50"
            />
            <button
              onClick={() => handleManualReindex()}
              disabled={!manualDocId.trim() || reindexing}
              className={`flex items-center justify-center space-x-1.5 px-4 py-2 rounded-xl text-xs font-semibold transition cursor-pointer ${
                manualDocId.trim() && !reindexing
                  ? 'bg-white/[0.08] hover:bg-white/[0.14] text-white border border-white/[0.15]'
                  : 'bg-white/[0.04] text-slate-500 border border-white/[0.05] cursor-not-allowed'
              }`}
            >
              {reindexing ? (
                <>
                  <RefreshCw className="w-3 h-3 animate-spin text-[#7C8CFF]" />
                  <span className="font-mono text-[11px]">Re-indexing...</span>
                </>
              ) : (
                <span>Re-index Document</span>
              )}
            </button>
          </div>

          {reindexResult && (
            <div className="mt-3 p-3 rounded-xl bg-[#29C995]/10 border border-[#29C995]/30 text-[#29C995] text-xs">
              <div className="font-semibold flex items-center space-x-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 text-[#29C995]" />
                <span>Re-index Completed</span>
              </div>
              <p className="mt-0.5 text-[11px] text-slate-300">{reindexResult.message}</p>
            </div>
          )}

          {reindexError && (
            <div className="mt-3 p-3 rounded-xl bg-[#F07178]/10 border border-[#F07178]/30 text-[#F07178] text-xs flex items-center space-x-2">
              <AlertCircle className="w-3.5 h-3.5 text-[#F07178] shrink-0" />
              <span>{reindexError}</span>
            </div>
          )}
        </div>

        {/* Knowledge Documents Corpus Table */}
        <div className="bg-[#0D1015] border border-white/[0.08] rounded-2xl p-5 shadow-elevated">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4">
            <h3 className="font-semibold text-xs tracking-tight text-white uppercase flex items-center space-x-2">
              <span>Ingested Corpus Catalog</span>
              <span className="font-mono text-[10px] text-slate-400 bg-white/[0.04] px-1.5 py-0.2 rounded border border-white/[0.08]">
                {ingestionHistory.length} Document(s) Persisted
              </span>
            </h3>

            {/* Search filter input */}
            <div className="relative">
              <Search className="w-3 h-3 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={tableFilter}
                onChange={(e) => setTableFilter(e.target.value)}
                placeholder="Filter by name or ID..."
                className="bg-[#08090C] border border-white/[0.08] rounded-lg pl-7 pr-3 py-1 text-[11px] text-slate-200 placeholder-slate-500 font-mono focus:outline-none focus:border-[#7C8CFF]/50"
              />
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="bg-[#08090C] text-slate-500 uppercase font-mono text-[9px] border-b border-white/[0.06]">
                <tr>
                  <th className="py-2.5 px-3">Filename</th>
                  <th className="py-2.5 px-3">Document ID</th>
                  <th className="py-2.5 px-3">Chunks</th>
                  <th className="py-2.5 px-3">Pages</th>
                  <th className="py-2.5 px-3">Status</th>
                  <th className="py-2.5 px-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.04]">
                {filteredHistory.length === 0 ? (
                  <tr>
                    <td colSpan="6" className="py-8 text-center text-slate-500 font-mono text-xs">
                      {loadingDocs ? 'Loading indexed documents from ChromaDB...' : 'No indexed documents found.'}
                    </td>
                  </tr>
                ) : (
                  filteredHistory.map((item, idx) => (
                    <tr key={item.document_id || idx} className="hover:bg-white/[0.02] transition">
                      <td className="py-2.5 px-3 font-medium text-slate-200 flex items-center space-x-2">
                        <FileText className="w-3.5 h-3.5 text-[#7C8CFF] shrink-0" />
                        <span className="truncate max-w-[160px]" title={item.filename}>
                          {item.filename}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 font-mono text-[#7C8CFF]">
                        <button
                          onClick={() => handleCopyDocId(item.document_id)}
                          title="Copy document_id"
                          className="hover:underline flex items-center space-x-1 cursor-pointer"
                        >
                          <span className="truncate max-w-[120px]">{item.document_id}</span>
                          {copiedId === item.document_id ? (
                            <Check className="w-2.5 h-2.5 text-[#29C995]" />
                          ) : (
                            <Copy className="w-2.5 h-2.5 text-slate-500 opacity-60 hover:opacity-100" />
                          )}
                        </button>
                      </td>
                      <td className="py-2.5 px-3 font-mono text-slate-300">{item.chunks}</td>
                      <td className="py-2.5 px-3 font-mono text-slate-300">{item.page_count || 1}</td>
                      <td className="py-2.5 px-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[9px] font-mono border ${
                            item.status === 'success' || item.status === 'reindexed' || item.status === 'indexed'
                              ? 'bg-[#29C995]/10 text-[#29C995] border-[#29C995]/30'
                              : 'bg-[#E9B65C]/10 text-[#E9B65C] border-[#E9B65C]/30'
                          }`}
                        >
                          {item.status || 'indexed'}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right">
                        <div className="flex items-center justify-end space-x-2">
                          <button
                            onClick={() => handleManualReindex(item.document_id)}
                            className="text-[10px] font-mono text-[#7C8CFF] hover:text-[#6878F5] hover:underline cursor-pointer"
                            title="Re-index document chunks"
                          >
                            Re-index
                          </button>
                          <button
                            onClick={() => handleDeleteDoc(item.document_id, item.filename)}
                            className="text-slate-500 hover:text-[#F07178] transition p-1 rounded hover:bg-white/[0.04] cursor-pointer"
                            title="Delete document from knowledge base"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
