const uploadForm = document.getElementById("uploadForm");
const pdfInput = document.getElementById("pdfInput");
const filePickerLabel = document.getElementById("filePickerLabel");
const uploadStatus = document.getElementById("uploadStatus");
const documentList = document.getElementById("documentList");
const docCount = document.getElementById("docCount");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const chatStatus = document.getElementById("chatStatus");
const chatLog = document.getElementById("chatLog");

const conversation = [];
const defaultFilePickerText = "Select one or more PDF files";

function setBadge(element, label, tone = "neutral") {
  element.textContent = label;
  element.className = `status-badge ${tone}`;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 KB";
  }
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let unitIndex = 0;
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024;
    unitIndex += 1;
  }
  return `${value.toFixed(value >= 10 || unitIndex === 0 ? 0 : 1)} ${units[unitIndex]}`;
}

function renderDocuments(documents) {
  documentList.innerHTML = "";
  docCount.textContent = `${documents.length} file${documents.length === 1 ? "" : "s"}`;
  docCount.className = `status-badge ${documents.length ? "success" : "neutral"}`;

  if (!documents.length) {
    const emptyState = document.createElement("li");
    emptyState.className = "document-item";
    const label = document.createElement("span");
    label.textContent = "No PDFs uploaded yet.";
    emptyState.appendChild(label);
    documentList.appendChild(emptyState);
    return;
  }

  documents.forEach((doc) => {
    const item = document.createElement("li");
    item.className = "document-item";

    const header = document.createElement("div");
    header.className = "document-item-header";

    const name = document.createElement("strong");
    name.textContent = doc.filename;

    const size = document.createElement("span");
    size.textContent = formatBytes(doc.size_bytes);

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete-button";
    deleteButton.textContent = "Delete";
    deleteButton.addEventListener("click", () => {
      void deleteDocument(doc.filename, deleteButton);
    });

    header.append(name, deleteButton);
    item.append(header, size);
    documentList.appendChild(item);
  });
}

function createSourcesElement(sources = []) {
  if (!sources.length) {
    return null;
  }

  const wrapper = document.createElement("div");
  wrapper.className = "sources";

  sources.forEach((source) => {
    const item = document.createElement("div");
    item.className = "source-item";

    const title = document.createElement("h3");
    title.textContent = `${source.filename}${source.page ? ` • page ${source.page}` : ""}`;

    const preview = document.createElement("p");
    preview.textContent = source.preview || "Context retrieved from the document.";

    item.append(title, preview);
    wrapper.appendChild(item);
  });

  return wrapper;
}

function appendMessage(role, content, sources = []) {
  const article = document.createElement("article");
  article.className = `message ${role}`;

  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.className = "message-body";
  body.textContent = content;

  article.append(meta, body);

  if (role === "assistant") {
    const sourcesElement = createSourcesElement(sources);
    if (sourcesElement) {
      article.appendChild(sourcesElement);
    }
  }

  chatLog.appendChild(article);
  chatLog.scrollTop = chatLog.scrollHeight;
}

async function refreshHealth() {
  try {
    const response = await fetch("/health");
    const payload = await response.json();

    if (!payload.gemini_configured) {
      setBadge(uploadStatus, "API key missing", "error");
      return;
    }

    if (payload.index_ready) {
      setBadge(uploadStatus, "Index ready", "success");
      return;
    }

    if (payload.documents_uploaded > 0) {
      setBadge(uploadStatus, "Files uploaded", "warning");
      return;
    }

    setBadge(uploadStatus, "Waiting", "neutral");
  } catch (error) {
    setBadge(uploadStatus, "Status unavailable", "warning");
  }
}

async function refreshDocuments() {
  try {
    const response = await fetch("/documents");
    const payload = await response.json();
    renderDocuments(payload.documents || []);
  } catch (error) {
    renderDocuments([]);
  }
}

async function deleteDocument(filename, button) {
  const confirmed = window.confirm(`Delete ${filename}?`);
  if (!confirmed) {
    return;
  }

  const originalLabel = button.textContent;
  button.disabled = true;
  button.textContent = "Deleting...";
  setBadge(uploadStatus, "Deleting...", "warning");

  try {
    const response = await fetch(`/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Delete failed.");
    }

    appendMessage(
      "assistant",
      payload.index_cleared
        ? `${filename} deleted. No PDFs are left, so the document index was cleared.`
        : `${filename} deleted. Rebuilt the index with ${payload.documents_indexed} remaining document(s).`
    );
    setBadge(uploadStatus, payload.index_cleared ? "Index cleared" : "Index updated", "success");
    await refreshDocuments();
    await refreshHealth();
  } catch (error) {
    setBadge(uploadStatus, error.message, "error");
    button.disabled = false;
    button.textContent = originalLabel;
  }
}

pdfInput.addEventListener("change", () => {
  const files = Array.from(pdfInput.files || []);
  if (!files.length) {
    filePickerLabel.textContent = defaultFilePickerText;
    return;
  }

  if (files.length === 1) {
    filePickerLabel.textContent = files[0].name;
    return;
  }

  filePickerLabel.textContent = `${files.length} PDF files selected`;
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = Array.from(pdfInput.files || []);

  const submitButton = uploadForm.querySelector("button");
  submitButton.disabled = true;
  setBadge(uploadStatus, "Indexing...", "warning");

  try {
    let response;

    if (files.length) {
      const formData = new FormData();
      files.forEach((file) => formData.append("files", file));
      response = await fetch("/upload", {
        method: "POST",
        body: formData,
      });
    } else {
      response = await fetch("/index", {
        method: "POST",
      });
    }

    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Upload failed.");
    }

    setBadge(uploadStatus, `${payload.documents_indexed} docs indexed`, "success");
    appendMessage(
      "assistant",
      `Indexed ${payload.documents_indexed} document(s) into FAISS with ${payload.chunks_indexed} chunks. You can start asking questions now.`
    );
    pdfInput.value = "";
    filePickerLabel.textContent = defaultFilePickerText;
    await refreshDocuments();
    await refreshHealth();
  } catch (error) {
    setBadge(uploadStatus, error.message, "error");
  } finally {
    submitButton.disabled = false;
  }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    setBadge(chatStatus, "Ask something first", "warning");
    return;
  }

  const priorHistory = conversation.slice(-8);
  appendMessage("user", question);
  questionInput.value = "";
  const submitButton = chatForm.querySelector("button");
  submitButton.disabled = true;
  setBadge(chatStatus, "Thinking...", "warning");

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        chat_history: priorHistory,
        top_k: 4,
      }),
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Question failed.");
    }

    conversation.push({ role: "user", content: question });
    conversation.push({ role: "assistant", content: payload.answer });
    appendMessage("assistant", payload.answer, payload.sources || []);
    setBadge(chatStatus, "Answered", "success");
  } catch (error) {
    appendMessage("assistant", error.message);
    setBadge(chatStatus, "Error", "error");
  } finally {
    submitButton.disabled = false;
  }
});

refreshDocuments();
refreshHealth();
