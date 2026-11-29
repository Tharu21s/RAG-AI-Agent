/**
 * API client service for Reasoning AI Agent Backend.
 *
 * Communicates with the FastAPI backend endpoints:
 * - GET /health
 * - POST /api/agent/run
 * - POST /api/documents/upload
 * - POST /api/documents/reindex
 */

const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '');

/**
 * Extracts human-readable error messages from standard FastAPI error payloads.
 */
async function parseErrorResponse(response) {
  let message = `Server error (${response.status})`;
  try {
    const errorJson = await response.json();
    if (errorJson && errorJson.detail) {
      if (Array.isArray(errorJson.detail)) {
        message = errorJson.detail.map((d) => d.msg || JSON.stringify(d)).join('; ');
      } else {
        message = String(errorJson.detail);
      }
    } else if (errorJson && errorJson.message) {
      message = String(errorJson.message);
    }
  } catch {
    // Response was not JSON
  }
  return message;
}

/**
 * Checks application health status.
 * @returns {Promise<{ status: string, service: string, environment: string }>}
 */
export async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE}/health`, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Backend is unreachable. Please verify FastAPI is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}

/**
 * Executes the reasoning agent on a user query.
 *
 * @param {Object} params
 * @param {string} params.query - The user query to execute
 * @param {string|null} [params.conversation_id] - Optional conversation session ID
 * @returns {Promise<import('./types').AgentRunResponse>}
 */
export async function runAgent({ query, conversation_id = null }) {
  if (!query || !query.trim()) {
    throw new Error('Query string cannot be empty.');
  }

  const payload = {
    query: query.trim(),
  };

  if (conversation_id && conversation_id.trim()) {
    payload.conversation_id = conversation_id.trim();
  }

  try {
    const response = await fetch(`${API_BASE}/api/agent/run`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Connection failed. Ensure the FastAPI backend is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}

/**
 * Uploads and indexes a PDF or TXT document into ChromaDB and BM25.
 *
 * @param {File} file - PDF or TXT file to upload
 * @param {Object} [options]
 * @param {boolean} [options.reindex=false] - Whether to force re-indexing
 * @returns {Promise<{ status: string, document_id: string, filename: string, chunks_created: int, message: string }>}
 */
export async function uploadDocument(file, { reindex = false } = {}) {
  if (!file) {
    throw new Error('Please select a file to upload.');
  }

  const ext = file.name.substring(file.name.lastIndexOf('.')).toLowerCase();
  if (!['.pdf', '.txt'].includes(ext)) {
    throw new Error(`Unsupported file type '${ext}'. Only .pdf and .txt files are supported.`);
  }

  const formData = new FormData();
  formData.append('file', file);

  const url = `${API_BASE}/api/documents/upload?reindex=${Boolean(reindex)}`;

  try {
    const response = await fetch(url, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Connection failed. Ensure the FastAPI backend is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}

/**
 * Re-indexes an existing document by its document ID.
 *
 * @param {string} document_id - Unique document identifier
 * @returns {Promise<{ status: string, document_id: string, filename: string, chunks_created: int, message: string }>}
 */
export async function reindexDocument(document_id) {
  if (!document_id || !document_id.trim()) {
    throw new Error('Document ID cannot be empty.');
  }

  try {
    const response = await fetch(`${API_BASE}/api/documents/reindex`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ document_id: document_id.trim() }),
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Connection failed. Ensure the FastAPI backend is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}

/**
 * Fetches all indexed documents in the knowledge base.
 *
 * @returns {Promise<{ documents: Array, total: number }>}
 */
export async function getDocuments() {
  try {
    const response = await fetch(`${API_BASE}/api/documents`, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Connection failed. Ensure the FastAPI backend is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}

/**
 * Deletes an indexed document from the knowledge base by document_id.
 *
 * @param {string} document_id - Unique document identifier
 * @returns {Promise<{ status: string, document_id: string, chunks_deleted: number, message: string }>}
 */
export async function deleteDocument(document_id) {
  if (!document_id || !document_id.trim()) {
    throw new Error('Document ID cannot be empty.');
  }

  try {
    const response = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(document_id.trim())}`, {
      method: 'DELETE',
      headers: {
        Accept: 'application/json',
      },
    });

    if (!response.ok) {
      const msg = await parseErrorResponse(response);
      throw new Error(msg);
    }

    return await response.json();
  } catch (err) {
    if (err instanceof TypeError && err.message.includes('fetch')) {
      throw new Error('Connection failed. Ensure the FastAPI backend is running at http://127.0.0.1:8000');
    }
    throw err;
  }
}
