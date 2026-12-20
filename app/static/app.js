const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function refresh() {
  const stats = await (await fetch("/api/stats")).json();
  $("stats").textContent =
    `${stats.documents} documents · ${stats.chunks} chunks indexed · ${stats.total_words.toLocaleString()} words`;
  const docs = await (await fetch("/api/documents")).json();
  $("documents").innerHTML = docs.map((d) => `
    <div class="doc"><div><strong>${esc(d.title)}</strong>
    <small>${d.words} words · ${d.chunk_count} chunks · ${esc(d.source)}</small></div>
    <button class="del" onclick="deleteDoc('${d.id}')">Delete</button></div>`).join("")
    || "<p class='meta'>No documents yet.</p>";
}

async function deleteDoc(id) {
  await fetch(`/api/documents/${id}`, { method: "DELETE" });
  refresh();
}

async function ask() {
  const q = $("question").value.trim();
  if (!q) return;
  const box = $("answer");
  box.classList.remove("hidden");
  box.innerHTML = "Searching documents…";
  const res = await fetch("/api/ask", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: q, top_k: 3 }),
  });
  const data = await res.json();
  if (!res.ok) { box.textContent = data.detail || "Something went wrong."; return; }
  box.innerHTML = `
    <span class="conf">Confidence ${(data.confidence * 100).toFixed(0)}%</span>
    <p>${esc(data.answer)}</p>
    ${data.citations.map((c) => `<div class="citation">
      <b>Source:</b> ${esc(c.document_title)} · chunk ${c.chunk_index + 1}
      · relevance ${c.score}<br>“${esc(c.excerpt)}…”</div>`).join("")}`;
}

$("askBtn").onclick = ask;
$("question").addEventListener("keydown", (e) => e.key === "Enter" && ask());
document.querySelectorAll(".chip").forEach((chip) =>
  chip.onclick = () => { $("question").value = chip.textContent; ask(); });

$("addBtn").onclick = async () => {
  const res = await fetch("/api/documents", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: $("docTitle").value, text: $("docText").value }),
  });
  const data = await res.json();
  $("docMsg").textContent = res.ok
    ? `✓ Indexed “${data.title}” (${data.chunk_count} chunks). Ask it anything!`
    : (data.detail?.[0]?.msg || data.detail || "Could not add document.");
  if (res.ok) { $("docTitle").value = ""; $("docText").value = ""; refresh(); }
};

$("fileInput").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/documents/upload", { method: "POST", body: form });
  const data = await res.json();
  $("docMsg").textContent = res.ok
    ? `✓ Uploaded & indexed “${data.title}” (${data.chunk_count} chunks).`
    : (data.detail || "Upload failed.");
  refresh();
};

$("analyzeBtn").onclick = async () => {
  const res = await fetch("/api/analyze", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: $("analyzeText").value }),
  });
  const data = await res.json();
  const box = $("analysis");
  box.classList.remove("hidden");
  if (!res.ok) { box.textContent = "Please paste at least 50 characters."; return; }
  box.innerHTML = `
    <p><strong>Summary:</strong> ${esc(data.summary)}</p>
    <p style="margin-top:12px">${data.keywords.map((k) =>
      `<span class="kw">${esc(k.term)}</span>`).join("")}</p>
    <p class="meta">Sentiment: <strong>${data.sentiment.label}</strong>
    (${data.sentiment.score}) · ${data.stats.words} words ·
    ${data.stats.sentences} sentences · ${data.stats.reading_time_minutes} min read</p>`;
};

refresh();
