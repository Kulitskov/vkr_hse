(() => {
  const state = {
    lang: "ru",
    category: null,
    clusters: [],
    busy: false,
  };

  const els = {
    form: document.getElementById("upload-form"),
    file: document.getElementById("file-input"),
    runBtns: document.querySelectorAll(".run-btn"),
    status: document.getElementById("status"),
    empty: document.getElementById("empty-state"),
    clusters: document.getElementById("clusters"),
    sidebar: document.getElementById("category-list"),
    langTabs: document.getElementById("lang-tabs"),
    fileLabel: document.querySelector(".file-pick span"),
  };

  els.file.addEventListener("change", () => {
    const f = els.file.files[0];
    els.fileLabel.textContent = f ? f.name : "Choose CSV/XLSX";
  });

  els.langTabs.addEventListener("click", (e) => {
    const t = e.target.closest(".lang");
    if (!t) return;
    els.langTabs.querySelectorAll(".lang").forEach((b) => b.classList.remove("active"));
    t.classList.add("active");
    state.lang = t.dataset.lang;
    state.category = null;
    render();
  });

  els.runBtns.forEach((btn) => btn.addEventListener("click", () => run(btn.dataset.mode)));

  async function run(mode) {
    if (state.busy) return;
    const f = els.file.files[0];
    if (!f) return setStatus("Pick a file first.", true);

    const fd = new FormData();
    fd.append("file", f);
    fd.append("mode", mode);

    state.busy = true;
    els.runBtns.forEach((b) => (b.disabled = true));
    setStatus(`Processing in ${mode.toUpperCase()} mode…`);

    try {
      const res = await fetch("/api/process", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || res.statusText);
      }
      const data = await res.json();
      state.clusters = data.clusters || [];
      els.empty.classList.add("hidden");
      setStatus(
        `[${(data.stats.mode || mode).toUpperCase()} · ${data.stats.categorizer || ""}] ` +
        `Got ${data.stats.kept} / ${data.stats.input} documents → ${data.stats.clusters} clusters.`
      );
      render();
    } catch (err) {
      setStatus(`Error: ${err.message}`, true);
    } finally {
      state.busy = false;
      els.runBtns.forEach((b) => (b.disabled = false));
    }
  }

  function setStatus(msg, isError = false) {
    els.status.textContent = msg;
    els.status.classList.toggle("error", isError);
    els.status.classList.toggle("hidden", !msg);
  }

  function categoryLabel(cat) {
    return (window.LABELS?.labels?.[state.lang] || {})[cat] || cat;
  }

  function clustersForLang() {
    return state.clusters.filter((c) => c.lang === state.lang);
  }

  function renderSidebar() {
    const counts = {};
    for (const c of clustersForLang()) {
      counts[c.category] = (counts[c.category] || 0) + 1;
    }
    const ordered = (window.LABELS?.categories || []);
    const html = [];
    const allCount = clustersForLang().length;
    html.push(
      `<li data-cat="" class="${state.category === null ? "active" : ""}">
        <span>${state.lang === "ru" ? "Все" : "All"}</span><span class="count">${allCount}</span>
      </li>`
    );
    for (const cat of ordered) {
      const n = counts[cat] || 0;
      if (n === 0) continue;
      html.push(
        `<li data-cat="${cat}" class="${state.category === cat ? "active" : ""}">
          <span>${categoryLabel(cat)}</span><span class="count">${n}</span>
        </li>`
      );
    }
    els.sidebar.innerHTML = html.join("");
    els.sidebar.querySelectorAll("li").forEach((li) => {
      li.addEventListener("click", () => {
        state.category = li.dataset.cat || null;
        render();
      });
    });
  }

  function renderClusters() {
    let list = clustersForLang();
    if (state.category) list = list.filter((c) => c.category === state.category);

    if (!list.length) {
      els.clusters.innerHTML = `<div class="empty">No clusters for this filter.</div>`;
      return;
    }

    els.clusters.innerHTML = list
      .map((c) => {
        const docsHtml = c.docs
          .map((d) => {
            const title = escape(d.title || (d.text || "").slice(0, 80));
            const titleHtml = d.url
              ? `<a href="${escape(d.url)}" target="_blank" rel="noopener">${title}</a>`
              : title;
            const meta = [d.source, d.published_at].filter(Boolean).map(escape).join(" · ");
            return `<li>
              <div class="title">${titleHtml}</div>
              <div class="source">${meta || ""}</div>
            </li>`;
          })
          .join("");

        const collapsed = c.docs.length > 4;
        return `<article class="cluster" data-id="${c.id}">
          <h3 class="headline">${escape(c.headline || "(no headline)")}</h3>
          <div class="meta">
            <span class="pill">${categoryLabel(c.category)}</span>
            <span>${c.size} ${state.lang === "ru" ? "статей" : "articles"}</span>
          </div>
          <ul class="docs ${collapsed ? "collapsed" : ""}">${docsHtml}</ul>
        </article>`;
      })
      .join("");
  }

  function render() {
    renderSidebar();
    renderClusters();
  }

  function escape(s) {
    return String(s ?? "").replace(/[&<>"']/g, (m) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[m]);
  }
})();
