import React, { useState, useEffect, useRef } from 'react';
import gsap from 'gsap';
import { Upload, Check, Copy, ChevronDown, ChevronUp, AlertCircle, RefreshCw } from 'lucide-react';
import { uploadDocument, reindexDocument, getDocuments, deleteDocument } from '../services/api';

export function DocumentsView() {
  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(false);

  // Simulated empty state check via ?empty=true for visual testing without purging data
  const isSimulatedEmpty = typeof window !== 'undefined' && window.location.search.includes('empty');
  const displayedDocs = isSimulatedEmpty ? [] : documents;

  // Upload state
  const [selectedFile, setSelectedFile] = useState(null);
  const [reindexMode, setReindexMode] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadError, setUploadError] = useState(null);
  const [isDragOver, setIsDragOver] = useState(false);

  // Advanced reindex
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [manualDocId, setManualDocId] = useState('');
  const [reindexingId, setReindexingId] = useState(null);
  const [reindexMessage, setReindexMessage] = useState(null);

  // Delete confirmation
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);

  // Copy ID feedback
  const [copiedId, setCopiedId] = useState(null);

  // Floating preview on cursor
  const [activePreviewText, setActivePreviewText] = useState('');
  const previewRef = useRef(null);
  const fileInputRef = useRef(null);

  const fetchDocuments = async () => {
    setLoadingDocs(true);
    try {
      const res = await getDocuments();
      if (res && res.documents) {
        setDocuments(res.documents);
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

  // Floating cursor preview using gsap.quickTo (desktop only)
  useEffect(() => {
    const isTouch = window.matchMedia('(pointer: coarse)').matches;
    const isReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (isTouch || isReduced || !previewRef.current) return;

    const el = previewRef.current;
    const setX = gsap.quickTo(el, 'x', { duration: 0.2, ease: 'power3.out' });
    const setY = gsap.quickTo(el, 'y', { duration: 0.2, ease: 'power3.out' });

    const handleMouseMove = (e) => {
      setX(e.clientX + 20);
      setY(e.clientY + 20);
    };

    window.addEventListener('mousemove', handleMouseMove, { passive: true });
    return () => window.removeEventListener('mousemove', handleMouseMove);
  }, []);

  const handleRowMouseEnter = (doc) => {
    const isTouch = window.matchMedia('(pointer: coarse)').matches;
    if (isTouch) return;

    const sample = doc.first_chunk || doc.preview || doc.summary || `Indexed document: ${doc.filename}. Ready for vector search and BM25 scoring.`;
    setActivePreviewText(sample);

    if (previewRef.current) {
      gsap.to(previewRef.current, { opacity: 1, scale: 1, duration: 0.2, ease: 'power2.out' });
    }
  };

  const handleRowMouseLeave = () => {
    if (previewRef.current) {
      gsap.to(previewRef.current, { opacity: 0, scale: 0.95, duration: 0.15, ease: 'power2.in' });
    }
  };

  // Upload handlers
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
      handleProcessUpload(file);
    }
  };

  const handleFileInputChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleProcessUpload(e.target.files[0]);
    }
  };

  const handleProcessUpload = async (file) => {
    if (!file || uploading) return;
    setUploading(true);
    setUploadResult(null);
    setUploadError(null);
    setUploadProgress(25);

    try {
      const progressTimer = setInterval(() => {
        setUploadProgress((p) => (p < 85 ? p + 15 : p));
      }, 200);

      const res = await uploadDocument(file, { reindex: reindexMode });
      clearInterval(progressTimer);
      setUploadProgress(100);
      setUploadResult(res);
      await fetchDocuments();
    } catch (err) {
      setUploadError(err.message || 'Upload failed');
    } finally {
      setUploading(false);
      setTimeout(() => setUploadProgress(0), 1500);
    }
  };

  const handleReindex = async (docId) => {
    setReindexingId(docId);
    setReindexMessage(null);
    try {
      const res = await reindexDocument(docId);
      setReindexMessage(`Reindexed successfully: ${res.chunks_indexed || 'All'} chunks updated`);
      await fetchDocuments();
    } catch (err) {
      setReindexMessage(`Reindex error: ${err.message}`);
    } finally {
      setReindexingId(null);
      setTimeout(() => setReindexMessage(null), 4000);
    }
  };

  const handleDelete = async (docId) => {
    setDeletingId(docId);
    try {
      await deleteDocument(docId);
      setConfirmDeleteId(null);
      await fetchDocuments();
    } catch (err) {
      alert(`Delete failed: ${err.message}`);
    } finally {
      setDeletingId(null);
    }
  };

  const handleCopyId = (id) => {
    navigator.clipboard.writeText(id);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 2000);
  };

  return (
    <div className="min-h-[calc(100vh-4rem)] max-w-5xl mx-auto py-8 px-4 sm:px-6 select-none relative">
      {/* Floating Chunk Preview Cursor Card (Desktop only) */}
      <div
        ref={previewRef}
        className="fixed top-0 left-0 w-80 p-4 bg-[#F7F4EE] border-2 border-[#0E0E10] text-[#0E0E10] shadow-xl pointer-events-none z-50 opacity-0 scale-95 font-sans"
        aria-hidden="true"
      >
        <span className="text-xs text-[#6B675F] block mb-1">First chunk preview</span>
        <p className="text-sm leading-relaxed line-clamp-4">{activePreviewText}</p>
      </div>

      {/* Page Title: "Archive" + "X documents" in graphite */}
      <div className="flex items-baseline space-x-3 pb-8 border-b-2 border-[#0E0E10]">
        <h1 className="font-display font-black text-4xl sm:text-6xl text-[#0E0E10] tracking-tight">
          Archive
        </h1>
        <span className="font-sans text-xl sm:text-2xl text-[#6B675F]">
          {displayedDocs.length} {displayedDocs.length === 1 ? 'document' : 'documents'}
        </span>
      </div>

      {/* Upload: Full-width Drop Band */}
      <div className="mt-8 space-y-4">
        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
          className={`w-full p-8 sm:p-12 border-2 border-dashed transition-colors duration-200 cursor-pointer flex flex-col items-center justify-center text-center ${
            isDragOver
              ? 'bg-[#FF4A1C] border-[#0E0E10] text-[#0E0E10]'
              : 'bg-[#F7F4EE] border-[#0E0E10]/30 hover:border-[#0E0E10] text-[#0E0E10]'
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.md"
            onChange={handleFileInputChange}
            className="hidden"
          />

          <Upload className={`w-8 h-8 mb-3 ${isDragOver ? 'text-[#0E0E10]' : 'text-[#6B675F]'}`} />

          {uploading ? (
            <div className="space-y-2 w-full max-w-xs">
              <span className="font-sans text-base font-medium text-[#0E0E10] block">
                Extracting and indexing chunks... ({uploadProgress}%)
              </span>
              <div className="w-full bg-[#0E0E10]/10 h-1.5 overflow-hidden">
                <div
                  className="bg-[#0E0E10] h-full transition-all duration-200"
                  style={{ width: `${uploadProgress}%` }}
                />
              </div>
            </div>
          ) : (
            <span className="font-sans text-base sm:text-lg font-medium text-[#0E0E10]">
              {isDragOver ? 'Release to upload file' : 'Drop a PDF or TXT here, or browse'}
            </span>
          )}
        </div>

        {/* Upload Controls & Results */}
        <div className="flex flex-wrap items-center justify-between gap-4 font-sans text-sm">
          <label className="flex items-center space-x-2 text-[#6B675F] hover:text-[#0E0E10] cursor-pointer">
            <input
              type="checkbox"
              checked={reindexMode}
              onChange={(e) => setReindexMode(e.target.checked)}
              className="w-4 h-4 accent-[#FF4A1C]"
            />
            <span>Force reindex existing chunks</span>
          </label>

          {/* Upload Success or Error Message */}
          {uploadResult && (
            <div className="flex items-center space-x-2 text-[#0E0E10] bg-[#F7F4EE] px-3 py-1 border border-[#0E0E10]/15">
              <Check className="w-4 h-4 text-[#2A3BFF]" />
              <span>
                Uploaded successfully: <strong className="font-mono">{uploadResult.chunks_created || uploadResult.chunks_count || 'All'}</strong> chunks indexed.
              </span>
            </div>
          )}

          {uploadError && (
            <div className="flex items-center space-x-2 text-[#FF4A1C] bg-[#F7F4EE] px-3 py-1 border border-[#FF4A1C]/30">
              <AlertCircle className="w-4 h-4" />
              <span>{uploadError}</span>
            </div>
          )}
        </div>
      </div>

      {/* Global Status Message for Reindexing */}
      {reindexMessage && (
        <div className="mt-4 p-3 bg-[#F7F4EE] border border-[#0E0E10]/20 font-sans text-sm text-[#0E0E10]">
          {reindexMessage}
        </div>
      )}

      {/* Editorial Document List */}
      <div className="mt-12 space-y-0 divide-y-2 divide-[#0E0E10] border-t-2 border-b-2 border-[#0E0E10]">
        {displayedDocs.length === 0 ? (
          <div className="py-16 text-center">
            <p className="font-sans text-lg text-[#6B675F]">
              No documents indexed yet. Drop a file above to begin.
            </p>
          </div>
        ) : (
          displayedDocs.map((doc) => {
            const docId = doc.document_id || '';
            const shortId = docId.length > 8 ? docId.slice(0, 8) : docId;
            const isConfirming = confirmDeleteId === docId;
            const isDeleting = deletingId === docId;
            const isReindexing = reindexingId === docId;

            return (
              <div
                key={docId || doc.filename}
                onMouseEnter={() => handleRowMouseEnter(doc)}
                onMouseLeave={handleRowMouseLeave}
                className="group p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-4 transition-colors duration-200 hover:bg-[#0E0E10] hover:text-[#ECE8DF]"
              >
                {/* Left: Filename & Metadata */}
                <div className="min-w-0 flex-1 space-y-1">
                  <h2 className="font-display font-bold text-2xl sm:text-3xl text-inherit truncate tracking-tight">
                    {doc.filename}
                  </h2>

                  <div className="flex flex-wrap items-center gap-x-4 text-sm font-sans text-[#6B675F] group-hover:text-[#ECE8DF]/70">
                    <span>
                      <strong className="font-mono text-inherit font-semibold">{doc.chunks_count ?? 1}</strong> chunks
                    </span>
                    <span>•</span>
                    <span>
                      <strong className="font-mono text-inherit font-semibold">{doc.pages_count ?? 1}</strong> {doc.pages_count === 1 ? 'page' : 'pages'}
                    </span>
                    <span>•</span>
                    {/* Truncated ID with copy-on-click */}
                    <button
                      onClick={() => handleCopyDocId(docId)}
                      className="inline-flex items-center space-x-1 underline underline-offset-4 hover:text-inherit cursor-pointer"
                      title="Click to copy document ID"
                    >
                      <span>id:</span>
                      <strong className="font-mono">{shortId}</strong>
                      {copiedId === docId ? (
                        <Check className="w-3.5 h-3.5 text-[#FF4A1C]" />
                      ) : (
                        <Copy className="w-3 h-3 opacity-60" />
                      )}
                    </button>
                  </div>
                </div>

                {/* Right: Plain Text Row Actions */}
                <div className="flex items-center space-x-6 text-sm font-sans">
                  {/* Reindex Action */}
                  <button
                    onClick={() => handleReindex(docId)}
                    disabled={isReindexing}
                    className="underline underline-offset-4 hover:text-[#FF4A1C] cursor-pointer transition-colors disabled:opacity-40"
                  >
                    {isReindexing ? 'Reindexing...' : 'Reindex'}
                  </button>

                  {/* Delete Action with Confirm Step */}
                  {isConfirming ? (
                    <div className="flex items-center space-x-3">
                      <span className="text-[#FF4A1C] font-medium">Delete?</span>
                      <button
                        onClick={() => handleDelete(docId)}
                        disabled={isDeleting}
                        className="text-[#FF4A1C] font-bold underline underline-offset-4 cursor-pointer"
                      >
                        {isDeleting ? 'Deleting...' : 'Yes, delete'}
                      </button>
                      <button
                        onClick={() => setConfirmDeleteId(null)}
                        className="underline underline-offset-4 cursor-pointer opacity-80"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      onClick={() => setConfirmDeleteId(docId)}
                      className="underline underline-offset-4 hover:text-[#FF4A1C] cursor-pointer transition-colors"
                    >
                      Delete
                    </button>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>

      {/* Advanced Disclosure: Manual Reindex by ID */}
      <div className="mt-8 pt-4">
        <button
          onClick={() => setShowAdvanced((prev) => !prev)}
          className="flex items-center space-x-2 font-sans text-sm text-[#6B675F] hover:text-[#0E0E10] cursor-pointer"
        >
          <span>Advanced options</span>
          {showAdvanced ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {showAdvanced && (
          <div className="mt-4 p-6 bg-[#F7F4EE] border border-[#0E0E10]/15 space-y-4 max-w-lg">
            <div>
              <label className="block font-sans text-sm text-[#0E0E10] font-medium mb-1">
                Reindex document by ID
              </label>
              <p className="font-sans text-xs text-[#6B675F] mb-3">
                Target a specific document ID to force re-extraction and BM25 index rebuild.
              </p>
              <div className="flex items-center space-x-2">
                <input
                  type="text"
                  value={manualDocId}
                  onChange={(e) => setManualDocId(e.target.value)}
                  placeholder="Paste document ID..."
                  className="flex-1 bg-transparent border-b-2 border-[#0E0E10] py-1.5 font-mono text-sm text-[#0E0E10] focus:outline-none"
                />
                <button
                  onClick={() => {
                    if (manualDocId.trim()) {
                      handleReindex(manualDocId.trim());
                      setManualDocId('');
                    }
                  }}
                  disabled={!manualDocId.trim()}
                  className="px-4 py-1.5 bg-[#0E0E10] text-[#ECE8DF] hover:bg-[#FF4A1C] hover:text-[#0E0E10] transition-colors font-sans text-sm cursor-pointer disabled:opacity-30"
                >
                  Reindex
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
