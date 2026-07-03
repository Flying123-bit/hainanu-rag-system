from __future__ import annotations


def dashboard_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>海南大学知识库智能问答</title>
  <style>
    :root {
      --page: #f3f6f4;
      --surface: #ffffff;
      --surface-soft: #f8faf8;
      --ink: #12201d;
      --muted: #697772;
      --line: #dde7e2;
      --line-strong: #c7d6cf;
      --deep: #123b35;
      --deep-2: #1f534b;
      --teal: #159484;
      --teal-soft: #e8f6f3;
      --blue: #3478d4;
      --blue-soft: #edf5ff;
      --gold: #a36918;
      --coral: #b64d25;
      --shadow: 0 18px 42px rgba(25, 43, 38, 0.12);
      --shadow-soft: 0 10px 26px rgba(25, 43, 38, 0.08);
      --radius: 8px;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      overflow-y: auto;
      background:
        linear-gradient(180deg, #fbfcfb 0%, var(--page) 48%, #eaf0ed 100%);
      color: var(--ink);
      font-family: "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
      letter-spacing: 0;
    }

    button, textarea, input {
      font: inherit;
    }

    button {
      border: 0;
      border-radius: var(--radius);
      cursor: pointer;
      transition: transform 160ms ease, box-shadow 160ms ease, background 160ms ease, border-color 160ms ease;
    }

    button:hover:not(:disabled) {
      transform: translateY(-1px);
    }

    button:disabled {
      opacity: 0.55;
      cursor: default;
    }

    .shell {
      min-height: 100vh;
      height: auto;
      display: grid;
      grid-template-rows: auto auto;
      overflow: visible;
    }

    header {
      background: rgba(255, 255, 255, 0.92);
      color: var(--ink);
      border-bottom: 1px solid var(--line);
      padding: 14px 24px;
      display: grid;
      grid-template-columns: minmax(280px, 1fr) auto;
      gap: 18px;
      align-items: center;
      box-shadow: 0 8px 24px rgba(25, 43, 38, 0.05);
    }

    .brand {
      min-width: 0;
    }

    .brand h1 {
      margin: 0;
      font-size: 22px;
      line-height: 1.25;
      font-weight: 800;
      color: var(--deep);
    }

    .brand p {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
    }

    .stats {
      display: grid;
      grid-template-columns: repeat(3, minmax(92px, 1fr));
      gap: 10px;
    }

    .stat {
      min-width: 104px;
      border: 1px solid var(--line);
      background: linear-gradient(180deg, #fff, #f6faf8);
      border-radius: var(--radius);
      padding: 10px 12px;
      box-shadow: var(--shadow-soft);
    }

    .stat b {
      display: block;
      font-size: 22px;
      line-height: 24px;
      color: var(--deep);
    }

    .stat span {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-size: 12px;
    }

    main {
      width: min(100%, 1540px);
      margin: 0 auto;
      padding: 18px 22px 20px;
      display: grid;
      grid-template-columns: minmax(520px, 1.14fr) minmax(430px, 0.86fr);
      gap: 16px;
      align-items: start;
      min-height: calc(100vh - 92px);
      overflow: visible;
    }

    .panel {
      background: rgba(255,255,255,0.96);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow-soft);
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }

    .chat {
      min-height: 0;
      height: calc(100vh - 112px);
      min-height: 640px;
      position: sticky;
      top: 18px;
      display: grid;
      grid-template-rows: auto 1fr auto;
      box-shadow: var(--shadow);
      border-color: #d2e0da;
    }

    .panel-head {
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: linear-gradient(180deg, #ffffff, #f8fbf9);
      min-width: 0;
    }

    .panel-title {
      min-width: 0;
    }

    .panel-title h2 {
      margin: 0;
      font-size: 16px;
      line-height: 20px;
      font-weight: 800;
    }

    .panel-title small {
      display: block;
      margin-top: 3px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      border: 1px solid var(--line);
      background: var(--surface-soft);
      border-radius: 999px;
      padding: 7px 10px;
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }

    .dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--teal);
      box-shadow: 0 0 0 4px rgba(15,148,136,0.12);
    }

    .messages {
      overflow: auto;
      padding: 22px;
      display: flex;
      flex-direction: column;
      gap: 16px;
      background:
        linear-gradient(180deg, rgba(248,250,248,0.92), rgba(255,255,255,0.95));
      min-height: 0;
    }

    .welcome {
      border: 1px solid var(--line);
      background: linear-gradient(180deg, #ffffff, #f7fbfa);
      border-radius: var(--radius);
      padding: 16px;
      box-shadow: var(--shadow-soft);
      max-width: 760px;
    }

    .welcome strong {
      display: block;
      font-size: 15px;
      margin-bottom: 6px;
    }

    .welcome p {
      margin: 0 0 11px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.7;
    }

    .quick-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }

    .quick {
      min-height: 34px;
      text-align: left;
      color: var(--ink);
      background: var(--surface-soft);
      border: 1px solid var(--line);
      padding: 8px 10px;
      font-weight: 700;
      font-size: 12px;
      box-shadow: none;
    }

    .quick:hover {
      border-color: #9bcac5;
      background: var(--teal-soft);
    }

    .msg {
      max-width: min(78%, 840px);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 14px 16px;
      white-space: pre-wrap;
      line-height: 1.82;
      font-size: 15px;
      box-shadow: 0 10px 24px rgba(25, 43, 38, 0.07);
    }

    .msg.user {
      align-self: flex-end;
      max-width: min(54%, 520px);
      background: var(--blue-soft);
      border-color: #b8d4f4;
      box-shadow: 0 10px 22px rgba(52, 120, 212, 0.12);
    }

    .msg.assistant {
      align-self: flex-start;
      background: #ffffff;
      border-color: #d8e4df;
    }

    .msg.loading {
      color: var(--muted);
      background: #fbfcfd;
    }

    .cite {
      display: inline-block;
      color: var(--teal);
      font-weight: 800;
      padding: 0 2px;
    }

    .meta-line {
      color: var(--muted);
      font-size: 12px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid #edf2f4;
    }

    .composer {
      border-top: 1px solid var(--line);
      padding: 14px;
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 12px;
      background: linear-gradient(180deg, #ffffff, #f8fbf9);
    }

    .input-wrap {
      position: relative;
    }

    textarea {
      width: 100%;
      resize: none;
      min-height: 58px;
      max-height: 150px;
      padding: 12px 13px;
      border: 1px solid var(--line-strong);
      border-radius: var(--radius);
      background: #ffffff;
      color: var(--ink);
      outline: none;
      line-height: 1.55;
      box-shadow: inset 0 1px 0 rgba(25,43,38,0.03);
    }

    textarea:focus {
      border-color: var(--teal);
      box-shadow: 0 0 0 3px rgba(15,148,136,0.12);
      background: #fff;
    }

    .send {
      min-width: 98px;
      padding: 0 18px;
      background: linear-gradient(180deg, #19a292, var(--teal));
      color: #fff;
      font-weight: 800;
      box-shadow: 0 12px 22px rgba(21,148,132,0.24);
    }

    .send:hover:not(:disabled) {
      background: #0b7f75;
    }

    .secondary {
      background: #ffffff;
      border: 1px solid var(--line-strong);
      color: var(--ink);
      min-height: 34px;
      padding: 7px 11px;
      font-weight: 700;
    }

    .secondary:hover:not(:disabled) {
      border-color: #9bcac5;
      background: var(--teal-soft);
      box-shadow: none;
    }

    .side {
      display: flex;
      flex-direction: column;
      gap: 14px;
      min-height: 0;
      min-width: 0;
      overflow: visible;
      padding-right: 0;
    }

    .section {
      padding: 13px 14px;
      min-width: 0;
      overflow: visible;
    }

    .kv {
      display: grid;
      grid-template-columns: 88px minmax(0, 1fr);
      gap: 9px 12px;
      font-size: 13px;
      line-height: 1.55;
    }

    .kv span:nth-child(odd) {
      color: var(--muted);
    }

    .kv b {
      min-width: 0;
      overflow-wrap: anywhere;
      font-weight: 800;
    }

    .chips {
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }

    .chip {
      border: 1px solid var(--line);
      background: var(--surface-soft);
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 12px;
      color: var(--muted);
      max-width: 100%;
      overflow-wrap: anywhere;
    }

    .chip.strong {
      color: #0b6d64;
      border-color: #a7d9d3;
      background: var(--teal-soft);
      font-weight: 800;
    }

    .trace-row, .doc-row {
      border: 1px solid var(--line);
      border-radius: var(--radius);
      padding: 11px;
      margin-bottom: 10px;
      background: linear-gradient(180deg, #ffffff, #fbfdfc);
      box-shadow: 0 6px 16px rgba(25, 43, 38, 0.04);
      min-width: 0;
    }

    .trace-row {
      border-left: 4px solid #93cfc7;
    }

    .trace-top, .doc-top {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      align-items: start;
      gap: 8px 12px;
      font-size: 13px;
      font-weight: 800;
      line-height: 1.45;
    }

    .trace-top span:first-child, .doc-top span:first-child {
      min-width: 0;
      overflow-wrap: anywhere;
      word-break: break-word;
    }

    .trace-top span:last-child, .doc-top span:last-child {
      max-width: 190px;
      text-align: right;
      overflow-wrap: anywhere;
      word-break: break-word;
      justify-self: end;
    }

    .bars {
      display: grid;
      gap: 6px;
      margin-top: 10px;
    }

    .bar {
      display: grid;
      grid-template-columns: 42px minmax(0, 1fr) 44px;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }

    .bar i {
      display: block;
      height: 8px;
      border-radius: 999px;
      background: #e5eee9;
      overflow: hidden;
    }

    .bar i em {
      display: block;
      height: 100%;
      background: linear-gradient(90deg, var(--teal), var(--blue));
    }

    .muted {
      color: var(--muted);
      font-size: 12px;
      line-height: 1.6;
      overflow-wrap: anywhere;
      word-break: break-word;
    }

    .trust-high { color: #0f8a61; }
    .trust-mid { color: var(--gold); }
    .trust-low { color: var(--coral); }

    .index-box {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      margin-top: 12px;
    }

    input {
      width: 100%;
      border: 1px solid var(--line-strong);
      border-radius: var(--radius);
      padding: 9px 10px;
      background: #ffffff;
      color: var(--ink);
      outline: none;
    }

    input:focus {
      border-color: var(--teal);
      box-shadow: 0 0 0 3px rgba(15,148,136,0.12);
    }

    @media (max-width: 1100px) {
      header {
        grid-template-columns: 1fr;
      }
      .stats {
        grid-template-columns: repeat(3, minmax(0, 1fr));
      }
      main {
        grid-template-columns: 1fr;
        min-height: 0;
        overflow: visible;
        width: 100%;
      }
      .chat {
        min-height: 680px;
        height: auto;
        position: static;
      }
      .side {
        overflow: visible;
      }
    }

    @media (max-width: 640px) {
      header, main {
        padding: 12px;
      }
      .brand h1 {
        font-size: 18px;
      }
      .stats {
        grid-template-columns: 1fr;
      }
      .composer, .index-box {
        grid-template-columns: 1fr;
      }
      .send {
        min-height: 42px;
      }
      .quick-grid {
        grid-template-columns: 1fr;
      }
      .msg {
        max-width: 100%;
      }
      .kv {
        grid-template-columns: 92px 1fr;
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="brand">
        <h1>海南大学知识库智能问答</h1>
        <p>混合检索 · 动态知识更新 · 会话记忆 · 来源可信度</p>
      </div>
      <div class="stats" aria-label="知识库统计">
        <div class="stat"><b id="docCount">-</b><span>资料文档</span></div>
        <div class="stat"><b id="chunkCount">-</b><span>知识片段</span></div>
        <div class="stat"><b id="eventCount">-</b><span>更新事件</span></div>
      </div>
    </header>

    <main>
      <section class="panel chat">
        <div class="panel-head">
          <div class="panel-title">
            <h2>对话问答</h2>
          </div>
          <button class="secondary" id="clearBtn" type="button">清空记忆</button>
        </div>

        <div class="messages" id="messages">
          <div class="welcome">
            <strong>可以直接开始提问</strong>
            <p>问海南大学的学校概况、招生、专业、校区生活、规章制度和办事入口。右侧会显示检索证据、来源可信度和知识库状态。</p>
            <div class="quick-grid">
              <button class="quick" type="button" data-q="海南大学是985还是211">海南大学是985还是211</button>
              <button class="quick" type="button" data-q="海南大学是不是双一流大学">海南大学是不是双一流</button>
              <button class="quick" type="button" data-q="海南大学有几个校区">海南大学有几个校区</button>
              <button class="quick" type="button" data-q="海南大学王牌专业有哪些">海南大学王牌专业有哪些</button>
              <button class="quick" type="button" data-q="海南大学宿舍条件怎么样">海南大学宿舍条件怎么样</button>
              <button class="quick" type="button" data-q="海南大学录取分数线是多少">海南大学录取分数线</button>
            </div>
          </div>
        </div>

        <div class="composer">
          <div class="input-wrap">
            <textarea id="question" autofocus placeholder="输入问题，例如：海南大学分数线 / 海南大学有哪些书院 / 海南大学图书馆电子资源怎么用"></textarea>
          </div>
          <button class="send" id="sendBtn" type="button">发送</button>
        </div>
      </section>

      <aside class="side">
        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">
              <h2>当前会话画像</h2>
              <small id="sessionId">-</small>
            </div>
            <span class="status-pill"><i class="dot"></i>运行中</span>
          </div>
          <div class="section">
            <div class="chips" id="memoryChips"><span class="chip">暂无记忆</span></div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">
              <h2>查询规划</h2>
              <small>Intent / Audit / Confidence</small>
            </div>
          </div>
          <div class="section">
            <div class="kv" id="planBox">
              <span>状态</span><b>等待提问</b>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">
              <h2>混合检索链路</h2>
              <small>BM25 / Vector / Fusion / Rerank</small>
            </div>
          </div>
          <div class="section" id="traceBox">
            <p class="muted">每次回答后展示检索命中的知识片段和多路分数。</p>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <div class="panel-title">
              <h2>知识库管理</h2>
              <small>资料统计和动态更新</small>
            </div>
            <button class="secondary" id="refreshBtn" type="button">刷新</button>
          </div>
          <div class="section">
            <div class="muted" id="distBox">加载中...</div>
            <div class="index-box">
              <input id="indexPath" value="course_knowledge\hainan_university" />
              <button class="secondary" id="indexBtn" type="button">重新索引</button>
            </div>
            <div id="docBox" style="margin-top:12px"></div>
          </div>
        </section>
      </aside>
    </main>
  </div>

  <script>
    let sessionId = localStorage.getItem("ragSessionId") || crypto.randomUUID();
    localStorage.setItem("ragSessionId", sessionId);

    const $ = (id) => document.getElementById(id);
    const messages = $("messages");

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function richText(s) {
      return esc(s).replace(/\[(S\d+)\]/g, '<span class="cite">[$1]</span>');
    }

    function addMessage(role, text, meta = "", loading = false) {
      const div = document.createElement("div");
      div.className = "msg " + role + (loading ? " loading" : "");
      div.innerHTML = richText(text) + (meta ? `<div class="meta-line">${esc(meta)}</div>` : "");
      messages.appendChild(div);
      messages.scrollTop = messages.scrollHeight;
      return div;
    }

    function bar(label, value) {
      const pct = Math.max(0, Math.min(1, Number(value || 0)));
      return `<div class="bar"><span>${label}</span><i><em style="width:${Math.round(pct * 100)}%"></em></i><span>${pct.toFixed(3)}</span></div>`;
    }

    function trustClass(label) {
      if (!label) return "";
      if (label.includes("最高") || label.includes("高可信")) return "trust-high";
      if (label.includes("参考")) return "trust-mid";
      return "trust-low";
    }

    function renderMemory(profile, text) {
      const box = $("memoryChips");
      const entries = Object.entries(profile || {}).filter(([, v]) => v);
      if (!entries.length && !text) {
        box.innerHTML = '<span class="chip">暂无记忆</span>';
        return;
      }
      box.innerHTML = entries.map(([k, v]) => `<span class="chip strong">${esc(k)}：${esc(v)}</span>`).join("") +
        (text ? `<span class="chip">${esc(text)}</span>` : "");
    }

    function renderPlan(diag, resolved) {
      const plan = diag?.query_plan || {};
      const audit = diag?.answer_audit || {};
      const cal = diag?.confidence_calibration || {};
      if (diag?.mode === "unsupported_precision_guard") {
        $("planBox").innerHTML = `
          <span>补全问题</span><b>${esc(resolved || "-")}</b>
          <span>状态</span><b>资料不足，已拒绝编造</b>
          <span>原因</span><b>${esc(diag.reason || "missing_official_specific_statistic")}</b>
          <span>建议</span><b>补充官方统计表后重新索引</b>
        `;
        return;
      }
      $("planBox").innerHTML = `
        <span>补全问题</span><b>${esc(resolved || "-")}</b>
        <span>意图</span><b>${esc(plan.intent || diag?.intent || diag?.mode || "-")}</b>
        <span>回答风格</span><b>${esc(plan.answer_style || "-")}</b>
        <span>规划置信度</span><b>${esc(plan.confidence ?? "-")}</b>
        <span>证据审计</span><b>${esc(audit.verdict || "-")}</b>
        <span>支持度</span><b>${esc(audit.support_score ?? "-")}</b>
        <span>来源可信</span><b>${esc(cal.avg_source_trust ?? "-")}</b>
        <span>引用覆盖</span><b>${esc(cal.citation_coverage ?? "-")}</b>
      `;
    }

    function fallbackTrace(retrieved) {
      return (retrieved || []).map((row, idx) => ({
        rank: idx + 1,
        title: row.title,
        section: row.section,
        bm25: row.bm25_score,
        vector: row.vector_score,
        fusion: 0,
        rerank: row.rerank_score,
        reasons: row.reasons || [],
        preview: ""
      }));
    }

    function renderTrace(trace, citations, retrieved, diag) {
      if (diag?.mode === "unsupported_precision_guard") {
        $("traceBox").innerHTML = `<div class="trace-row">
          <div class="trace-top"><span>没有可用于作答的精确官方数据</span><span class="trust-low">拒绝编造</span></div>
          <div class="muted" style="margin-top:8px">系统检索到了相邻资料，但没有检索到能直接支持该问题的官方统计表或明确数字，因此本轮不展示为有效引用。</div>
        </div>`;
        return;
      }
      const rows = (trace && trace.length) ? trace : fallbackTrace(retrieved);
      const citationById = {};
      (citations || []).forEach(c => citationById[c.id] = c);
      if (!rows.length) {
        $("traceBox").innerHTML = '<p class="muted">本轮是追问、直接回答或没有检索链路。</p>';
        return;
      }
      $("traceBox").innerHTML = rows.slice(0, 8).map(row => {
        const c = citationById["S" + row.rank] || {};
        return `<div class="trace-row">
          <div class="trace-top"><span>S${row.rank} ${esc(row.title || "-")}</span><span class="${trustClass(c.trust_label)}">${esc(c.trust_label || "未分级")}</span></div>
          <div class="muted">${esc(row.section || "-")} · ${esc((row.reasons || []).join(" / "))}</div>
          <div class="bars">
            ${bar("BM25", row.bm25)}
            ${bar("向量", row.vector)}
            ${bar("融合", row.fusion)}
            ${bar("重排", row.rerank)}
          </div>
          <div class="muted" style="margin-top:8px">${esc(row.preview || c.preview || "")}</div>
        </div>`;
      }).join("");
    }

    async function post(url, body) {
      const res = await fetch(url, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body || {})
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "request failed");
      return data;
    }

    async function loadStats() {
      const res = await fetch("/api/stats");
      const data = await res.json();
      $("docCount").textContent = data.stats.documents;
      $("chunkCount").textContent = data.stats.chunks;
      $("eventCount").textContent = data.stats.events;
      $("distBox").textContent = "来源分布：" + (data.distribution || []).map(x => `${x.extension}:${x.documents}`).join("，");
      $("docBox").innerHTML = (data.documents || []).slice(0, 8).map(d =>
        `<div class="doc-row"><div class="doc-top"><span>${esc(d.title)}</span><span>${esc(d.chunk_count)}片段</span></div><div class="muted">${esc(d.source_uri)}</div></div>`
      ).join("");
    }

    async function ask(preset) {
      const q = (preset || $("question").value).trim();
      if (!q) return;
      $("question").value = "";
      $("sendBtn").disabled = true;
      addMessage("user", q);
      const loading = addMessage("assistant", "正在检索知识库并生成回答...", "", true);
      try {
        const data = await post("/ask", {question: q, top_k: 7, session_id: sessionId});
        sessionId = data.session_id || sessionId;
        localStorage.setItem("ragSessionId", sessionId);
        $("sessionId").textContent = "Session " + sessionId.slice(0, 8);
        loading.remove();
        addMessage("assistant", data.answer, `置信度 ${data.confidence} · 延迟 ${data.latency_ms} ms`);
        renderMemory(data.profile || {}, data.memory || "");
        renderPlan(data.diagnostics || {}, data.resolved_question);
        renderTrace(data.diagnostics?.retrieval_trace || [], data.citations || [], data.retrieved || [], data.diagnostics || {});
        loadStats();
      } catch (err) {
        loading.remove();
        addMessage("assistant", "请求失败：" + err.message);
      } finally {
        $("sendBtn").disabled = false;
        $("question").focus();
      }
    }

    async function clearMemory() {
      await post("/api/session/clear", {session_id: sessionId});
      renderMemory({}, "");
      addMessage("assistant", "已清空当前 Web 会话记忆。");
    }

    async function reindex() {
      $("indexBtn").disabled = true;
      try {
        const path = $("indexPath").value.trim();
        const data = await post("/index", {paths: [path], delete_missing: false});
        addMessage("assistant", "索引完成：" + JSON.stringify(data.stats || data));
        loadStats();
      } catch (err) {
        addMessage("assistant", "索引失败：" + err.message);
      } finally {
        $("indexBtn").disabled = false;
      }
    }

    $("sendBtn").addEventListener("click", () => ask());
    $("question").addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        ask();
      }
    });
    document.querySelectorAll(".quick").forEach(btn => {
      btn.addEventListener("click", () => ask(btn.dataset.q || ""));
    });
    $("clearBtn").addEventListener("click", clearMemory);
    $("refreshBtn").addEventListener("click", loadStats);
    $("indexBtn").addEventListener("click", reindex);
    $("sessionId").textContent = "Session " + sessionId.slice(0, 8);
    loadStats();
    $("question").focus();
  </script>
</body>
</html>"""
