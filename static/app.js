const state = {
  demoQuestions: [],
};

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

// Accessible Tablist Controller
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function selectTab(targetTab) {
    tabs.forEach((tab, idx) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.setAttribute("tabindex", active ? "0" : "-1");
      panels[idx].hidden = !active;
    });
    if (targetTab.id === "tab-inspector") {
      loadInspector();
    } else if (targetTab.id === "tab-eval") {
      loadLatestEval();
    }
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      let next = null;
      if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
      if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      if (e.key === "Home") next = tabs[0];
      if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        e.preventDefault();
        selectTab(next);
        next.focus();
      }
    });
  });
}

async function refreshStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  document.getElementById("pill-chunks").textContent = `ChromaDB: ${data.indexed_chunks} chunks (${data.indexed_pages.length} pages)`;
  document.getElementById("pill-model").textContent = `SBERT: ${data.embedding_model}`;
  document.getElementById("pill-llm").textContent = `LLM: ${data.llm_model}`;

  if (data.indexed_chunks > 0) {
    document.getElementById("stat-vs").textContent = `${data.indexed_chunks} vectors stored`;
  }

  const chipsEl = document.getElementById("demo-chips");
  chipsEl.innerHTML = '<span class="chips-label">Demo Questions:</span>';
  (data.demo_questions || []).forEach((q, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = idx === 2 ? `Demo ${idx + 1} (Refusal Test)` : `Demo ${idx + 1}`;
    btn.title = q;
    btn.addEventListener("click", () => {
      document.getElementById("question-input").value = q;
    });
    chipsEl.appendChild(btn);
  });
}

function updatePipelineStrip(summary) {
  if (!summary) return;
  if (summary.ocr) {
    document.getElementById("stat-ocr").textContent = `${summary.ocr.total_pages} pages · ${summary.ocr.avg_confidence}% conf (${summary.ocr.elapsed_seconds}s)`;
  }
  if (summary.clean) {
    document.getElementById("stat-clean").textContent = `-${summary.clean.headers_footers_removed} H/F · -${summary.clean.page_numbers_removed} pg# · -${summary.clean.duplicate_lines_removed} dup`;
  }
  if (summary.chunk) {
    document.getElementById("stat-chunk").textContent = `${summary.chunk.total_chunks} chunks · ${summary.chunk.semantic_breakpoints} breakpoints`;
  }
  if (summary.embed) {
    document.getElementById("stat-embed").textContent = `${summary.embed.num_vectors} × ${summary.embed.embedding_dim}d (${summary.embed.elapsed_seconds}s)`;
  }
  if (summary.vector_store) {
    document.getElementById("stat-vs").textContent = `${summary.vector_store.stored_count} chunks persisted`;
  }
}

async function indexDefault() {
  const btn = document.getElementById("btn-index-default");
  const fb = document.getElementById("index-feedback");
  btn.disabled = true;
  fb.textContent = "Running Steps 1–5 (OCR -> Clean -> Semantic Chunk -> SBERT -> ChromaDB)…";
  try {
    const res = await fetch("/api/index/default", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Indexing failed");
    updatePipelineStrip(data);
    fb.textContent = `Indexed ${data.input} cleanly into ChromaDB (${data.vector_store.stored_count} semantic chunks).`;
    await refreshStatus();
  } catch (err) {
    fb.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function uploadAndIndex(e) {
  e.preventDefault();
  const input = document.getElementById("file-input");
  const fb = document.getElementById("index-feedback");
  if (!input.files.length) {
    fb.textContent = "Please choose a scanned PDF or one or more page images first.";
    return;
  }
  const btn = document.getElementById("btn-upload");
  btn.disabled = true;
  fb.textContent = `Uploading ${input.files.length} file(s) and running Steps 1–5 OCR pipeline…`;
  try {
    const form = new FormData();
    Array.from(input.files).forEach((f) => form.append("files", f));
    const res = await fetch("/api/index/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload indexing failed");
    updatePipelineStrip(data);
    fb.textContent = `Indexed uploaded document(s): ${data.uploaded_files.join(", ")} (${data.vector_store.stored_count} chunks).`;
    await refreshStatus();
  } catch (err) {
    fb.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function askQuestion(e) {
  e.preventDefault();
  const q = document.getElementById("question-input").value.trim();
  if (!q) return;
  const mode = document.getElementById("retrieval-mode").value;
  const btn = document.getElementById("btn-ask");
  btn.disabled = true;
  btn.textContent = "Searching & Generating…";

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, mode }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Query failed");

    const ansArea = document.getElementById("answer-area");
    const badge = document.getElementById("answer-badge");
    const cites = document.getElementById("answer-citations");
    const ansText = document.getElementById("answer-text");

    ansArea.hidden = false;
    ansArea.classList.toggle("refusal", Boolean(data.is_refusal));
    badge.className = data.is_refusal ? "badge badge-refusal" : "badge badge-ok";
    badge.textContent = data.is_refusal ? "Refused (Not in Document)" : `Grounded Answer (${data.model})`;
    cites.textContent = data.cited_pages.length
      ? `Cited Pages: ${data.cited_pages.map((p) => `Page ${p}`).join(", ")}`
      : data.is_refusal ? "Zero fabrication" : "";
    ansText.textContent = data.answer;

    document.getElementById("retrieval-summary").textContent =
      `${data.mode === "hybrid_rrf" ? "Hybrid BM25+Dense RRF" : "Naive Dense"} · Top ${data.top_k_chunks.length}`;

    const chunksEl = document.getElementById("chunks-list");
    chunksEl.innerHTML = data.top_k_chunks
      .map((c) => `
        <article class="chunk-card">
          <div class="chunk-meta">
            <span class="page-tag">Page ${c.page_number}</span>
            <span class="score-tag">Rank #${c.final_rank}</span>
            <span class="score-tag">RRF: ${Number(c.rrf_score).toFixed(5)}</span>
            <span class="score-tag">Dense: ${c.dense_rank ? `#${c.dense_rank} (${Number(c.dense_score).toFixed(3)})` : "—"}</span>
            <span class="score-tag">BM25: ${c.bm25_rank ? `#${c.bm25_rank} (${Number(c.bm25_score).toFixed(2)})` : "—"}</span>
          </div>
          <p class="chunk-body">${escapeHtml(c.text)}</p>
        </article>
      `)
      .join("");

    const candDetails = document.getElementById("candidates-details");
    const candGrid = document.getElementById("candidates-grid");
    candDetails.hidden = false;
    candGrid.innerHTML = `
      <div class="cand-box">
        <strong>Dense Candidates (ChromaDB)</strong>
        <ul>${(data.dense_candidates || []).map((d) => `<li>#${d.dense_rank} Page ${d.page_number} (${d.chunk_id}) sim=${d.dense_score}</li>`).join("")}</ul>
      </div>
      <div class="cand-box">
        <strong>BM25 Keyword Candidates</strong>
        <ul>${(data.bm25_candidates || []).length ? data.bm25_candidates.map((b) => `<li>#${b.bm25_rank} Page ${b.page_number} (${b.chunk_id}) score=${b.bm25_score}</li>`).join("") : "<li>No keyword matches</li>"}</ul>
      </div>
    `;
  } catch (err) {
    alert(`Query error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Hybrid Search & Answer";
  }
}

async function loadInspector() {
  const res = await fetch("/api/inspector");
  const data = await res.json();

  if (data.ocr_stats || data.cleaning_stats || data.chunking_stats) {
    updatePipelineStrip({
      ocr: data.ocr_stats,
      clean: data.cleaning_stats,
      chunk: data.chunking_stats,
      embed: data.embedding_stats,
      vector_store: data.vector_store_stats,
    });
  }

  const cleanSum = document.getElementById("inspector-cleaning-summary");
  if (data.cleaning_stats) {
    const cs = data.cleaning_stats;
    cleanSum.innerHTML = `
      <span class="pill">Raw Chars: ${cs.raw_chars_total}</span>
      <span class="pill">Cleaned Chars: ${cs.cleaned_chars_total}</span>
      <span class="pill">Headers/Footers Removed: ${cs.headers_footers_removed}</span>
      <span class="pill">Page Numbers Removed: ${cs.page_numbers_removed}</span>
      <span class="pill">Duplicate Lines Removed: ${cs.duplicate_lines_removed}</span>
      <span class="pill">Normalizations: ${cs.normalized_replacements}</span>
    `;
  } else {
    cleanSum.innerHTML = '<span class="muted">Click "Rebuild Sample Handbook" or upload a file in this session to inspect live OCR & cleaning diffs. Stored ChromaDB chunks are shown on the right.</span>';
  }

  const pagesEl = document.getElementById("inspector-pages");
  if (data.cleaned_pages && data.cleaned_pages.length) {
    pagesEl.innerHTML = data.cleaned_pages
      .map((cp, i) => {
        const raw = (data.ocr_pages || [])[i];
        return `
          <div class="inspect-item">
            <strong>Page ${cp.page_number}</strong> (${cp.raw_chars} → ${cp.cleaned_chars} chars)
            <details style="margin-top:0.35rem;">
              <summary>Raw OCR text</summary>
              <pre>${escapeHtml(raw ? raw.raw_text : "")}</pre>
            </details>
            <pre>${escapeHtml(cp.cleaned_text)}</pre>
          </div>
        `;
      })
      .join("");
  } else {
    pagesEl.innerHTML = '<p class="muted">No in-memory OCR run yet in this server session. Rebuild or upload a document to inspect raw OCR pages.</p>';
  }

  const chunksEl = document.getElementById("inspector-chunks");
  chunksEl.innerHTML = (data.chunks || [])
    .map((ch) => `
      <div class="inspect-item">
        <strong>${escapeHtml(ch.chunk_id)}</strong> · <span class="page-tag">Page ${ch.page_number}</span>
        <pre>${escapeHtml(ch.text)}</pre>
      </div>
    `)
    .join("");
}

function renderEvalData(data) {
  const metricsEl = document.getElementById("eval-metrics-grid");
  const summary = data.summary || {};
  const pipeA = summary.naive_dense;
  const pipeB = summary.hybrid_rrf;

  if (!pipeA && !pipeB) {
    metricsEl.innerHTML = '<p class="muted">No evaluation results yet. Click "Run Step 8 Evaluation" to run Pipeline A vs Pipeline B.</p>';
    document.getElementById("eval-tbody").innerHTML = "";
    return;
  }

  const metrics = [
    { label: "Hit Rate @ 3", key: "hit_rate_at_3" },
    { label: "MRR (Mean Reciprocal Rank)", key: "mrr" },
    { label: "Answer Correctness", key: "answer_correctness" },
    { label: "Faithfulness", key: "faithfulness" },
    { label: "Refusal Rate", key: "refusal_rate" },
  ];

  metricsEl.innerHTML = metrics
    .map((m) => `
      <div class="metric-card">
        <h3>${m.label}</h3>
        <div class="metric-pair"><span>A. Naive Dense:</span><strong>${pipeA ? Number(pipeA[m.key]).toFixed(3) : "—"}</strong></div>
        <div class="metric-pair"><span>B. Hybrid RRF:</span><strong>${pipeB ? Number(pipeB[m.key]).toFixed(3) : "—"}</strong></div>
      </div>
    `)
    .join("");

  const tbody = document.getElementById("eval-tbody");
  tbody.innerHTML = (data.rows || [])
    .map((r) => `
      <tr>
        <th>${escapeHtml(r.mode === "hybrid_rrf" ? "B. Hybrid RRF" : "A. Naive Dense")}</th>
        <td>${escapeHtml(r.question_id)}</td>
        <td>${r.should_refuse ? "Yes" : "No"}</td>
        <td>${r.expected_page || "—"}</td>
        <td>${escapeHtml(r.retrieved_pages)}</td>
        <td>${r.hit_at_3 === "" ? "—" : r.hit_at_3}</td>
        <td>${r.reciprocal_rank === "" ? "—" : r.reciprocal_rank}</td>
        <td>${Number(r.answer_correctness).toFixed(3)}</td>
        <td>${Number(r.faithfulness).toFixed(3)}</td>
        <td>${r.is_refusal ? "Yes" : "No"}</td>
      </tr>
    `)
    .join("");
}

async function loadLatestEval() {
  const res = await fetch("/api/evaluate/latest");
  const data = await res.json();
  renderEvalData(data);
}

async function runEval() {
  const btn = document.getElementById("btn-run-eval");
  btn.disabled = true;
  btn.textContent = "Running Pipeline A vs B…";
  try {
    const useJudge = document.getElementById("chk-llm-judge").checked;
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ use_llm_judge: useJudge }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Evaluation failed");
    renderEvalData(data);
  } catch (err) {
    alert(`Evaluation failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Step 8 Evaluation";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  refreshStatus();
  document.getElementById("btn-index-default").addEventListener("click", indexDefault);
  document.getElementById("upload-form").addEventListener("submit", uploadAndIndex);
  document.getElementById("ask-form").addEventListener("submit", askQuestion);
  document.getElementById("btn-refresh-inspector").addEventListener("click", loadInspector);
  document.getElementById("btn-run-eval").addEventListener("click", runEval);
});
