// Example data for the page. Served by max_ai (serve_web), the page asks the server first and this file answers only
// what the server does not have yet (404 not_here). From a plain static server, it answers everything.
(() => {
  "use strict";

  // a max_ai server answers /api/ping; asked once, before the page's own scripts run
  const live = (() => {
    try {
      const request = new XMLHttpRequest();
      request.open("GET", "/api/ping", false);
      request.send();
      return request.status === 200 && JSON.parse(request.responseText).max_ai === true;
    } catch { return false; }
  })();

  const HOME = "/home/user";
  const PROJECT = `${HOME}/demo-project`;
  const now = () => Date.now() / 1000;
  const T0 = now();

  // ---- what the example knows ----------------------------------------------------------------------------------------
  const settingsValues = { show_thinking: "full", web_theme: "dark", notify: "off", progress_updates: false,
                           next_question: false };
  const sessions = [
    { id: "s-demo-1", title: "Build a sales dashboard", cwd: PROJECT, project: PROJECT, pinned: true },
    { id: "s-demo-2", title: "Fix the login form", cwd: PROJECT, project: PROJECT },
    { id: "s-demo-3", title: "Plan the week", cwd: `${HOME}/.max_ai/chats/s-demo-3`, project: null },
  ].map((s, i) => ({ ...s, updated: T0 - i * 3600, asked: T0 - i * 3600, archived: false }));
  const files = {
    [PROJECT]: [
      { name: "src", directory: true }, { name: "README.md" }, { name: "dashboard.py" }, { name: "sales.csv" },
    ],
    [`${PROJECT}/src`]: [{ name: "app.py" }, { name: "charts.py" }],
  };
  const texts = {
    "README.md": "# Demo project\n\nA small project to show the **workspace** panel.\n",
    "dashboard.py": "from src.charts import bar\n\n\ndef main() -> None:\n    bar('sales.csv')\n",
    "sales.csv": "month,total\nJanuary,1200\nFebruary,1500\nMarch,1800\n",
    "app.py": "print('hello from the sandbox')\n",
    "charts.py": "def bar(path: str) -> None:\n    print(f'chart of {path}')\n",
  };
  const history = {
    "s-demo-1": [
      { type: "user", text: "Make a dashboard of sales.csv", n: 0, at: T0 - 120, images: 0, pictures: [] },
      { type: "thought", text: "I will read the file first, then draw a bar chart.", at: T0 - 118 },
      { type: "tool", name: "bash", args: { command: "head sales.csv" }, done: true, ok: true, status: "0.1s",
        output: texts["sales.csv"].trim(), at: T0 - 117 },
      { type: "assistant", text: "The file has **3 months**. Here is the plan:\n\n1. Read `sales.csv`\n"
          + "2. Draw a bar chart\n\n```python\nimport csv\nrows = list(csv.DictReader(open('sales.csv')))\n```",
        at: T0 - 110 },
      { type: "turn_end", status: "done", summary: "", at: T0 - 100 },
    ],
  };

  const row = (s) => ({ id: s.id, title: s.title, updated: s.updated, asked: s.asked,
                        project: s.project ? s.project.split("/").pop() : "No project", branch: "", calls: 2,
                        busy: false, pinned: !!s.pinned, archived: !!s.archived });
  const sessionState = (s) => ({
    id: s.id, title: s.title, cwd: s.cwd, busy: false, project: s.project, stopping: false, retry: null,
    transport_notice: null, elsewhere: false, pinned: !!s.pinned, archived: false, image_max_bytes: 4000000,
    model: "claude-sonnet-5-5", reasoning_effort: "medium", efforts: ["low", "medium", "high"], compaction: null,
    progress_updates: false, next_question: false, suggestion_turn: null, provider: "anthropic",
    models_scope: "Anthropic", connection: "current", account: null, service: "Anthropic API key",
    context_tokens: 12400, context_window: 200000, context_share: 0.06, cost: "$0.04", model_calls: 2, since: null,
    steer: true, commands: 1, items: 6, undo_off: false, queued: [], queued_messages: [], pending: {},
  });
  const overview = (cwd) => {
    const inProject = sessions.filter((s) => s.project === PROJECT);
    const loose = sessions.filter((s) => !s.project);
    return {
      version: "0.0.0-mock", message_modes: ["steer", "queue"], cwd: cwd === undefined ? PROJECT : cwd,
      no_project: { path: null, name: "No project", missing: false, sessions: loose.map(row), count: loose.length,
                    archived: 0 },
      home: HOME, sessions: (cwd === null ? loose : inProject).map(row),
      image_input_max: 20000000, image_max_bytes: 4000000, model: "claude-sonnet-5-5", reasoning_effort: "medium",
      models_scope: "Anthropic", service: "Anthropic API key", connection: "current", connection_names: {},
      projects: [{ path: PROJECT, name: "demo-project", missing: false, sessions: inProject.map(row),
                   count: inProject.length, archived: 0 }],
      projects_total: 1, pinned: sessions.filter((s) => s.pinned).map(row), trust: true, project: PROJECT,
      efforts: ["low", "medium", "high"], default_efforts: ["low", "medium", "high"],
      theme: settingsValues.web_theme, show_thinking: settingsValues.show_thinking, ready: true, git: true,
    };
  };
  const models = () => ({ models: ["claude-sonnet-5-5", "claude-opus-5-5"], current: "claude-sonnet-5-5",
                          models_scope: "Anthropic",
                          efforts: { "claude-sonnet-5-5": ["low", "medium", "high"],
                                     "claude-opus-5-5": ["low", "medium", "high"] } });
  const settings = () => ({
    credentials: [
      { id: "anthropic", label: "Anthropic API key", name: "Anthropic", present: true, source: "saved",
        detail: "ANTHROPIC_API_KEY", provider: "anthropic", primary: true },
      { id: "openai", label: "OpenAI API key", name: "OpenAI", present: false, source: "",
        detail: "OPENAI_API_KEY", provider: "openai-responses", primary: true },
    ],
    signin: { url: null, error: null, done: false, code: null, service: null },
    provider: "anthropic", model: "claude-sonnet-5-5", current: "anthropic", gateway: false, api_base: null,
    connection_name: null, connection_credential: { ready: true }, values: { ...settingsValues },
    mcp: [{ name: "github", target: "https://api.githubcopilot.com/mcp", kind: "url" }],
    skills: [{ name: "html-report", description: "Turns data into an HTML report.", path: `${HOME}/skills/html-report` }],
    instructions: null, home: `${HOME}/.max_ai`, version: "0.0.0-mock",
    paths: { config: `${HOME}/.max_ai/settings.json`, sessions: `${HOME}/.max_ai/sessions` },
  });
  const listFolder = (asked) => {
    const folder = !asked || asked === "." ? PROJECT : asked.startsWith("/") ? asked : `${PROJECT}/${asked}`;
    return { root: PROJECT, folder, cut: false,
    items: (files[folder] || []).map((f) => ({ name: f.name, path: `${folder}/${f.name}`, directory: !!f.directory,
                                                bytes: (texts[f.name] || "").length, modified: T0, symlink: false })),
    };
  };
  const preset = (id, name, provider, env) => ({ id, name, config: { provider, auth: "api_key", api_key_env: env } });
  const connections = () => ({
    active: "c-anthropic",
    items: [{ id: "c-anthropic", name: "Anthropic", default_model: "claude-sonnet-5-5", models: null,
              config: { provider: "anthropic", auth: "api_key", api_key_env: "ANTHROPIC_API_KEY" },
              credential: { source: "saved", variable: "ANTHROPIC_API_KEY", ready: true, saved: true } }],
    presets: [preset("anthropic", "Anthropic", "anthropic", "ANTHROPIC_API_KEY"),
              preset("openai", "OpenAI", "openai-responses", "OPENAI_API_KEY"),
              preset("openrouter", "OpenRouter", "openai-chat", "OPENROUTER_API_KEY")],
  });
  const fileInfo = (path) => ({ path, name: path.split("/").pop(), can_open: true, can_browse: false, can_edit: true,
                                 can_preview: false, reveal_label: "Show in folder" });
  const preview = (path) => {
    const info = fileInfo(path);
    const text = texts[info.name];
    if (text === undefined) throw { status: 415, error: "The example has no content for this file." };
    if (info.name.endsWith(".csv")) {
      return { ...info, kind: "csv", size: text.length, rows: text.trim().split("\n").map((l) => l.split(",")),
               cut: false };
    }
    return { ...info, kind: "text", size: text.length, text };
  };

  // ---- the example terminal: it echoes what is typed and answers a few commands ---------------------------------------
  const terminals = new Map();
  const terminalRead = (t, after = 0) => ({ id: t.id, cwd: PROJECT, owner: t.owner, started: t.started, name: t.name,
                                            output: t.output.slice(after), reset: false, cursor: t.output.length,
                                            exit: null });
  const PROMPT = "\x1b[32muser@sandbox\x1b[0m:\x1b[34m~/demo-project\x1b[0m$ ";
  const answer = (line) => {
    if (line === "ls") return Object.keys(texts).slice(0, 3).join("  ") + "  src";
    if (line === "pwd") return PROJECT;
    if (line.startsWith("cat ")) return (texts[line.slice(4).trim()] || "cat: no such file").replace(/\n/g, "\r\n");
    return line ? `${line.split(" ")[0]}: example terminal, no real shell yet` : "";
  };
  const terminal = (body) => {
    if (body.action === "start") {
      const t = { id: `t${terminals.size + 1}`, owner: body.session, started: now(), name: body.name || "",
                  output: PROMPT, line: "" };
      terminals.set(t.id, t);
      return terminalRead(t);
    }
    const t = terminals.get(body.id);
    if (!t) throw { status: 404, error: "No such terminal in this session." };
    if (body.action === "input") {
      for (const ch of body.text) {
        if (ch === "\r") {
          const said = answer(t.line.trim());
          t.output += "\r\n" + (said ? said + "\r\n" : "") + PROMPT;
          t.line = "";
        } else if (ch === "\x7f") {
          if (t.line) { t.line = t.line.slice(0, -1); t.output += "\b \b"; }
        } else { t.line += ch; t.output += ch; }
      }
    } else if (body.action === "close") terminals.delete(body.id);
    return { ok: true };
  };

  // ---- the routes ---------------------------------------------------------------------------------------------------
  const find = (id) => sessions.find((s) => s.id === id);
  const routes = (method, path, q, body) => {
    const parts = path.split("/").filter(Boolean);
    if (path === "/api/ticket") return { ticket: "mock", expires_in: 3600 };
    if (path === "/api/ping") return { build: "mock", version: "0.0.0-mock", busy: false, pid: 1 };
    if (path === "/api/state") return overview(q.get("no_project") === "1" ? null : q.get("cwd") || undefined);
    if (path === "/api/models") return models();
    if (path === "/api/settings") {
      if (method === "POST" && body.values) Object.assign(settingsValues, body.values);
      if (method === "POST" && body.key) settingsValues[body.key] = body.value;
      return settings();
    }
    if (path === "/api/commands") return { commands: [{ name: "review", description: "Review the changes", kind: "user" }] };
    if (path === "/api/search") {
      const needle = (q.get("q") || "").toLowerCase();
      return { hits: sessions.filter((s) => s.title.toLowerCase().includes(needle)).map((s) => ({ ...row(s), line: "" })),
               projects: [] };
    }
    if (path === "/api/archived") return { hits: [] };
    if (path === "/api/files") {
      const needle = (q.get("q") || "").toLowerCase();
      return { files: Object.keys(texts).filter((n) => n.toLowerCase().includes(needle)) };
    }
    if (path === "/api/projects") return { path: body.path || PROJECT };
    if (path === "/api/trust") return { ok: true };
    if (path === "/api/model-icons") return {};
    if (path === "/api/sessions" && method === "POST") {
      const s = { id: `s-new-${sessions.length + 1}`, title: "", cwd: body.cwd || PROJECT,
                  project: body.project === null ? null : body.cwd || PROJECT, updated: now(), asked: now() };
      sessions.unshift(s);
      return { id: s.id, state: sessionState(s) };
    }
    if (parts[0] === "api" && parts[1] === "mcp") return { tools: [{ name: "search_code", description: "Search code." }] };
    if (parts[0] === "api" && parts[1] === "sessions" && parts[2]) {
      const s = find(parts[2]) || (live && { id: parts[2], title: "", cwd: PROJECT, project: null });
      if (!s) throw { status: 404, error: "No such session." };
      const action = parts[3];
      if (!action) return { state: sessionState(s), history: history[s.id] || [], asset_ticket: "mock",
                            asset_ticket_expires_in: 3600 };
      if (action === "models") return models();
      if (action === "config") return { state: sessionState(s) };
      if (action === "title") { s.title = body.title; return { state: sessionState(s) }; }
      if (action === "flag") { s[body.name] = !!body.on; return { state: sessionState(s) }; }
      if (action === "delete") { sessions.splice(sessions.indexOf(s), 1); return { ok: true }; }
      if (action === "changes") return { files: [], commit: null };
      if (action === "context") return { items: [], tokens: 12400, window: 200000 };
      if (action === "file-info") return fileInfo(q.get("path") || "");
      if (action === "file-preview") return preview(q.get("path") || "");
      if (action === "message") return { result: "queued" };
      if (action === "interrupt" || action === "shell" || action === "unqueue") return { ok: true };
      return { ok: true };
    }
    if (parts[0] === "api" && parts[1] === "workbench") {
      const action = parts[2];
      if (action === "state") return method === "POST" ? { ok: true } : {};
      if (action === "connections") return connections();
      if (action === "limits") return { items: [] };
      if (action === "files") return listFolder(q.get("path") || PROJECT);
      if (action === "git") return { root: PROJECT, branch: "main", branches: ["main", "feat/dashboard"],
        files: [{ index: " ", worktree: "M", path: "dashboard.py", from: null }],
        log: "a1b2c3d\tmarvin\t2 hours ago\tFirst version of the dashboard", upstream: "origin/main", ahead: 1,
        behind: 0, worktrees: [], remotes: ["origin"], stashes: [] };
      if (action === "git-summary") return { branch: "main", changed: 1, ahead: 1, behind: 0 };
      if (action === "git-diff") return { patch: "@@ -1,3 +1,4 @@\n from src.charts import bar\n+import csv\n",
                                          cut: false, path: q.get("path") };
      if (action === "terminal") return terminal(body);
      if (action === "terminals") {
        const after = Number(q.get("after") || 0);
        return { items: [...terminals.values()].filter((t) => !q.get("id") || t.id === q.get("id"))
                   .map((t) => terminalRead(t, after)) };
      }
      if (action === "csv") return { rows: texts["sales.csv"].trim().split("\n").map((l) => l.split(",")), cut: false,
                                     path: q.get("path") };
      if (action === "usage" || action === "tasks") {
        const used = [["claude-sonnet-5-5", 0.06], ["claude-opus-5-5", 0.11], ["deepseek-v4", 0.02]];
        return { items: sessions.map((s, i) => ({ ...row(s), cost: used[i % 3][1], cost_known: true,
          model: used[i % 3][0], service: "Anthropic API key", plan: false, input: 12000, output: 400,
          status: "done", seen: 0, summary: "" })), note: "Example data." };
      }
      if (action === "health") return { version: "0.0.0-mock", pid: 1, started: T0, busy: false, build: "mock",
        home: `${HOME}/.max_ai`, git: true, disk_free: 50e9, ui_bytes: 0, terminals: terminals.size, config_ok: true,
        config_error: null };
      if (action === "skills") return { items: [{ name: "html-report", text: "---\nname: html-report\n---\n",
                                                  path: `${HOME}/skills/html-report/SKILL.md` }] };
      if (action === "advanced") return { values: {}, defaults: { models: {}, reasoning_effort: "medium" },
                                         providers: ["anthropic", "openai-chat"] };
      if (action === "scripts") return { items: [], project: PROJECT };
      return { items: [] };
    }
    throw { status: 404, error: `The example has no answer for ${path}.` };
  };

  // ---- fetch and EventSource, answered here instead of by a server ----------------------------------------------------
  const realFetch = window.fetch.bind(window);
  window.fetch = async (input, options = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    if (!url.pathname.startsWith("/api/")) return realFetch(input, options);
    if (live) {
      const answer = await realFetch(input, options);
      if (answer.status !== 404) return answer;
      const said = await answer.clone().json().catch(() => ({}));
      if (said.code !== "not_here") return answer;
    }
    const method = (options.method || "GET").toUpperCase();
    let body = {};
    try { body = options.body ? JSON.parse(options.body) : {}; } catch { body = {}; }
    if (body && typeof body === "object" && !body.session) body.session = url.searchParams.get("session");
    try {
      const data = routes(method, url.pathname, url.searchParams, body);
      return new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
    } catch (err) {
      if (!err || !err.status) throw err;
      console.warn("[mock]", method, url.pathname, err.error);
      return new Response(JSON.stringify({ error: err.error }), { status: err.status });
    }
  };

  // one stream per open session: it says hello with the session's state and then stays quiet
  if (!live) window.EventSource = class {
    static CONNECTING = 0; static OPEN = 1; static CLOSED = 2;
    constructor(url) {
      this.url = url;
      this.readyState = 1;
      const id = new URL(url, location.href).pathname.split("/")[3];
      const s = find(id);
      setTimeout(() => {
        if (s && this.onmessage) {
          this.onmessage({ data: JSON.stringify({ type: "hello", state: sessionState(s), resumed: false, seq: 0 }) });
        }
        this.onopen?.({});
      }, 0);
    }
    addEventListener(name, fn) { if (name === "message") this.onmessage = fn; else if (name === "open") this.onopen = fn; }
    removeEventListener() {}
    close() { this.readyState = 2; }
  };

  // what auth.js gave the page: there is no sign-in in the example
  window.freehandAuthHeaders = () => ({});
  window.freehandSavedState = {};
})();
