const API_URL = "http://127.0.0.1:8000/api/agent/run";
let currentConversationId = null;

const newChatBtn = document.getElementById("newChat");
if (newChatBtn) {
  newChatBtn.addEventListener("click", () => {
    currentConversationId = null;
    const output = document.getElementById("output");
    output.textContent = "Started a new conversation session.";
    output.className = "";
    const queryInput = document.getElementById("query");
    if (queryInput) queryInput.value = "";
  });
}

document.getElementById("run").addEventListener("click", async () => {
  const queryInput = document.getElementById("query");
  const query = queryInput.value.trim();
  const output = document.getElementById("output");
  const runBtn = document.getElementById("run");

  // Validate incoming query
  if (!query) {
    output.textContent = "Please type something.";
    output.className = "";
    return;
  }

  // Display loading status
  output.textContent = "Thinking...";
  output.className = "loading-msg";
  runBtn.disabled = true;

  try {
    const payload = { query };
    if (currentConversationId) {
      payload.conversation_id = currentConversationId;
    }

    const response = await fetch(API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let errorMsg = `Server error (${response.status})`;
      try {
        const errorJson = await response.json();
        if (errorJson && errorJson.detail) {
          if (Array.isArray(errorJson.detail)) {
            errorMsg = errorJson.detail.map(d => d.msg || JSON.stringify(d)).join("; ");
          } else {
            errorMsg = String(errorJson.detail);
          }
        }
      } catch (_) {
        // Response was not JSON
      }
      showError(output, errorMsg);
      return;
    }

    const data = await response.json();
    if (data.conversation_id) {
      currentConversationId = data.conversation_id;
    }
    renderResponse(data);
  } catch (err) {
    showError(
      output,
      `Connection failed. Ensure the FastAPI backend is running at ${API_URL}.`
    );
  } finally {
    runBtn.disabled = false;
  }
});

function showError(container, message) {
  container.textContent = "";
  container.className = "error-msg";
  container.textContent = `Error: ${message}`;
}

function renderResponse(res) {
  const output = document.getElementById("output");
  output.textContent = "";
  output.className = "";

  if (!res || res.error) {
    showError(output, res?.error || "No response received");
    return;
  }

  // Safe DOM manipulation using textContent to prevent XSS
  const fragment = document.createDocumentFragment();

  // Generated Answer (Phase 3A / 3B Local LLM Output)
  if (res.generated_answer) {
    const answerTitle = document.createElement("b");
    answerTitle.textContent = "Answer:";
    fragment.appendChild(answerTitle);
    fragment.appendChild(document.createElement("br"));

    const answerDiv = document.createElement("div");
    answerDiv.style.margin = "4px 0 10px 0";
    answerDiv.style.whiteSpace = "pre-wrap";
    answerDiv.style.lineHeight = "1.4";
    answerDiv.textContent = res.generated_answer;
    fragment.appendChild(answerDiv);
  }

  // Best Match Title & Text
  const bestMatchTitle = document.createElement("b");
  bestMatchTitle.textContent = "Best Match:";
  fragment.appendChild(bestMatchTitle);
  fragment.appendChild(document.createElement("br"));

  const bestMatchText = document.createElement("div");
  bestMatchText.style.margin = "4px 0 8px 0";
  bestMatchText.textContent = res.best_match?.text ?? "No match";
  fragment.appendChild(bestMatchText);

  // Score
  appendKeyValue(
    fragment,
    "Score:",
    res.best_match?.score !== undefined ? String(res.best_match.score) : "N/A"
  );

  // Source
  appendKeyValue(fragment, "Source:", res.best_match?.source ?? "N/A");

  // Planner Decision
  appendKeyValue(fragment, "Planner Decision:", res.planner_decision ?? "N/A");

  // Fallback Used
  appendKeyValue(fragment, "Fallback Used:", res.used_fallback_tool ? "Yes" : "No");

  // Trace Panel (Diagnostics & Latency)
  if (res.trace) {
    const traceBtn = document.createElement("button");
    traceBtn.id = "traceBtn";
    traceBtn.className = "trace-btn";
    traceBtn.textContent = "Show Trace";

    const tracePanel = document.createElement("pre");
    tracePanel.id = "tracePanel";
    tracePanel.style.display = "none";
    tracePanel.textContent = JSON.stringify(res.trace, null, 2);

    traceBtn.addEventListener("click", () => {
      const isHidden = tracePanel.style.display === "none";
      tracePanel.style.display = isHidden ? "block" : "none";
      traceBtn.textContent = isHidden ? "Hide Trace" : "Show Trace";
    });

    fragment.appendChild(traceBtn);
    fragment.appendChild(tracePanel);
  }

  output.appendChild(fragment);
}

function appendKeyValue(parent, label, value) {
  const bold = document.createElement("b");
  bold.textContent = label;
  parent.appendChild(bold);
  parent.appendChild(document.createTextNode(" " + value));
  parent.appendChild(document.createElement("br"));
}
