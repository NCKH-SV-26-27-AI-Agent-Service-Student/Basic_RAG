const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const fileLabel = document.querySelector("#fileLabel");
const fileHint = document.querySelector("#fileHint");
const uploadForm = document.querySelector("#uploadForm");
const uploadButton = document.querySelector("#uploadButton");
const uploadFeedback = document.querySelector("#uploadFeedback");
const queryForm = document.querySelector("#queryForm");
const queryInput = document.querySelector("#queryInput");
const generateInput = document.querySelector("#generateInput");
const topKInput = document.querySelector("#topKInput");
const queryButton = document.querySelector("#queryButton");
const queryFeedback = document.querySelector("#queryFeedback");
const results = document.querySelector("#results");
const answerBlock = document.querySelector("#answerBlock");
const sourcesGrid = document.querySelector("#sourcesGrid");

function setFeedback(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle("error", error);
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  const text = button.querySelector("span");
  if (busy) {
    button.dataset.label = text.textContent;
    text.textContent = label;
  } else {
    text.textContent = button.dataset.label || text.textContent;
  }
}

function errorMessage(payload, fallback) {
  return payload?.error?.message || payload?.detail || fallback;
}

function updateFile(file) {
  if (!file) return;
  fileLabel.textContent = file.name;
  fileHint.textContent = `${(file.size / 1024).toFixed(1)} KB · Markdown`;
}

fileInput.addEventListener("change", () => updateFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((eventName) =>
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  }),
);
["dragleave", "drop"].forEach((eventName) =>
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  }),
);
dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (!file) return;
  const transfer = new DataTransfer();
  transfer.items.add(file);
  fileInput.files = transfer.files;
  updateFile(file);
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    setFeedback(uploadFeedback, "Hãy chọn một file Markdown trước.", true);
    return;
  }
  const body = new FormData();
  body.append("file", file);
  setBusy(uploadButton, true, "Đang xử lý...");
  setFeedback(uploadFeedback, "Đang lưu, chunk và lập chỉ mục tài liệu...");
  try {
    const response = await fetch("/v1/documents/upload", {
      method: "POST",
      body,
    });
    const payload = await response.json();
    if (!response.ok)
      throw new Error(errorMessage(payload, "Upload thất bại."));
    setFeedback(
      uploadFeedback,
      `${payload.filename} đã sẵn sàng · ${payload.n_chunks} chunks · ID: ${payload.document_id}`,
    );
    document.querySelector("#chunkCount").textContent = payload.n_chunks;
    document.querySelector("#documentCount").textContent = payload.n_documents;
    await refreshHealth();
  } catch (error) {
    setFeedback(uploadFeedback, error.message, true);
  } finally {
    setBusy(uploadButton, false);
  }
});

queryForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  setBusy(queryButton, true, "Đang tìm...");
  setFeedback(queryFeedback, "Đang truy xuất nguồn liên quan...");
  try {
    const response = await fetch("/v1/rag/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(topKInput.value),
        generate: generateInput.checked,
        include_context_text: true,
      }),
    });
    const payload = await response.json();
    if (!response.ok)
      throw new Error(errorMessage(payload, "Không thể chạy truy vấn."));
    renderResults(payload);
    setFeedback(
      queryFeedback,
      payload.answer_status === "no_context"
        ? "Không tìm thấy nguồn phù hợp."
        : "Đã hoàn tất truy vấn.",
    );
  } catch (error) {
    setFeedback(queryFeedback, error.message, true);
  } finally {
    setBusy(queryButton, false);
  }
});

function renderResults(payload) {
  results.hidden = false;
  results.scrollIntoView({ behavior: "smooth", block: "start" });
  document.querySelector("#resultTime").textContent =
    `${Math.round(payload.timing_ms.total_ms)} ms · ${payload.answer_status}`;
  answerBlock.classList.toggle("empty", !payload.answer);
  answerBlock.textContent =
    payload.answer ||
    "Chưa có câu trả lời sinh từ LLM. Các nguồn truy xuất được hiển thị bên dưới.";
  sourcesGrid.replaceChildren();
  payload.sources.forEach((source) => {
    const card = document.createElement("article");
    card.className = "source";
    const meta = document.createElement("div");
    meta.className = "source-meta";
    const title = document.createElement("span");
    title.className = "source-title";
    title.textContent = source.document_id;
    title.title = source.document_id;
    const rank = document.createElement("span");
    rank.textContent = `[S${source.rank}]`;
    meta.append(title, rank);
    const text = document.createElement("p");
    text.textContent =
      source.text || source.section || "Nguồn không có nội dung hiển thị.";
    card.append(meta, text);
    sourcesGrid.append(card);
  });
}

async function refreshHealth() {
  try {
    const response = await fetch("/healthz");
    const health = await response.json();
    const dot = document.querySelector("#statusDot");
    const text = document.querySelector("#statusText");
    dot.classList.toggle("ready", response.ok);
    dot.classList.toggle("error", !response.ok);
    text.textContent = response.ok
      ? `${health.n_chunks} chunks · hệ thống sẵn sàng`
      : "Hệ thống chưa sẵn sàng";
    if (health.n_chunks)
      document.querySelector("#chunkCount").textContent = health.n_chunks;
  } catch {
    document.querySelector("#statusDot").classList.add("error");
    document.querySelector("#statusText").textContent =
      "Không kết nối được API";
  }
}

refreshHealth();
