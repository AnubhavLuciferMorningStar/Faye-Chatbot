"use strict";

// Everything the page says about the assistant (name, tagline, colour, starter
// questions, greeting) comes from the server. Only generic interface words live here.
const TIMING = { revealMinMs: 500, revealMaxMs: 2200, msPerChar: 12, nearBottomPx: 80 };
const KEYS = { token: "chat.token", theme: "chat.theme" };

const $ = (selector) => document.querySelector(selector);
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const state = { token: null, user: null, config: null, sessionId: null, busy: false, stickToBottom: true, greeting: "" };

// Browser storage can be blocked, so every access is guarded.
const tabStore = {
  get(key) { try { return sessionStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { sessionStorage.setItem(key, value); } catch { /* ignore */ } },
  del(key) { try { sessionStorage.removeItem(key); } catch { /* ignore */ } },
};
const prefStore = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* ignore */ } },
};

/* ------------------------------------------------------------------ helpers */

function newSessionId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join("");
}

function pickInk(hex) {
  const m = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return "#ffffff";
  let h = m[1];
  if (h.length === 3) h = h.split("").map((c) => c + c).join("");
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
  const lin = (c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const luminance = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  return luminance > 0.45 ? "#10201f" : "#ffffff";
}

function setBusy(busy) {
  state.busy = busy;
  $("#send").disabled = busy;
  document.querySelectorAll(".orb[data-state]").forEach((orb) => {
    if (orb.id === "head-orb") orb.dataset.state = busy ? "working" : "idle";
  });
  const status = $("#head-status");
  status.classList.toggle("busy", busy);
  if (!busy) status.textContent = "Ready";
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401 && path !== "/api/login") {
    signOut();
    throw new Error("Please sign in again.");
  }
  return response;
}

async function errorText(response) {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") return data.detail;
  } catch { /* fall through */ }
  return "Something went wrong. Please try again.";
}

/* ------------------------------------------------------------------ theming */

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
}

function initTheme() {
  const saved = prefStore.get(KEYS.theme);
  const system = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  applyTheme(saved || system);
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    prefStore.set(KEYS.theme, next);
  });
}

function applyBranding(config) {
  const name = config.bot_name;
  document.title = name;
  document.documentElement.style.setProperty("--accent", config.accent);
  document.documentElement.style.setProperty("--accent-ink", pickInk(config.accent));
  document.querySelectorAll(".orb-letter").forEach((el) => { el.textContent = name.charAt(0); });
  const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="32" fill="${config.accent}"/>` +
    `<text x="32" y="43" font-size="34" font-style="italic" font-family="Georgia,serif" text-anchor="middle" fill="${pickInk(config.accent)}">${name.charAt(0).replace(/[<>&"]/g, "")}</text></svg>`;
  $("#favicon").href = `data:image/svg+xml,${encodeURIComponent(icon)}`;
  ["#login-name", "#rail-name", "#head-name"].forEach((id) => { $(id).textContent = name; });
  $("#login-tagline").textContent = config.tagline;
  $("#login-id-label").textContent = config.id_label;
  $("#input").placeholder = `Message ${name}`;
  if (config.verify_label) {
    $("#verify-row").hidden = false;
    $("#login-verify-label").textContent = config.verify_label;
    $("#login-verify").required = true;
  }
}

/* -------------------------------------------------------------------- login */

function showLogin() {
  $("#app").hidden = true;
  $("#login").hidden = false;
  $("#login-id").focus();
}

function showApp() {
  $("#login").hidden = true;
  $("#app").hidden = false;
  $("#who-name").textContent = state.user.name;
  $("#empty-greeting").textContent = state.greeting;
  renderChips();
  startNewChat();
  loadSessions();
  $("#input").focus();
}

function signOut() {
  tabStore.del(KEYS.token);
  Object.assign(state, { token: null, user: null, sessionId: null, busy: false });
  $("#thread").replaceChildren();
  $("#sessions").replaceChildren();
  setBusy(false);
  $("#login-form").reset();
  showLogin();
}

$("#login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const errorBox = $("#login-error");
  const submit = $("#login-submit");
  errorBox.textContent = "";
  submit.disabled = true;
  try {
    const response = await api("/api/login", {
      method: "POST",
      body: JSON.stringify({
        user_id: $("#login-id").value.trim(),
        verify: state.config.verify_label ? $("#login-verify").value : null,
      }),
    });
    if (!response.ok) throw new Error(await errorText(response));
    const data = await response.json();
    state.token = data.token;
    state.user = data.user;
    state.greeting = data.greeting;
    tabStore.set(KEYS.token, data.token);
    showApp();
  } catch (error) {
    errorBox.textContent = error.message;
    const card = $("#login-form");
    card.classList.remove("shake");
    void card.offsetWidth; // restart the animation
    card.classList.add("shake");
  } finally {
    submit.disabled = false;
  }
});

/* ----------------------------------------------------------------- sessions */

function formatWhen(iso) {
  const date = new Date(iso);
  const today = new Date();
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { day: "numeric", month: "short" });
}

async function loadSessions() {
  const nav = $("#sessions");
  try {
    const response = await api("/api/sessions");
    if (!response.ok) return;
    const { sessions } = await response.json();
    nav.replaceChildren();
    if (!sessions.length) {
      const note = document.createElement("p");
      note.className = "sessions-empty";
      note.textContent = "Your chats will appear here.";
      nav.append(note);
      return;
    }
    sessions.forEach((session) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "session";
      if (session.session_id === state.sessionId) button.setAttribute("aria-current", "true");
      const title = document.createElement("span");
      title.className = "session-title";
      title.textContent = session.title;
      const when = document.createElement("span");
      when.className = "session-when";
      when.textContent = formatWhen(session.updated_at);
      button.append(title, when);
      button.addEventListener("click", () => openSession(session.session_id));
      nav.append(button);
    });
  } catch { /* the list is a convenience, ignore failures */ }
}

function startNewChat() {
  state.sessionId = newSessionId();
  $("#thread").replaceChildren();
  $("#empty").hidden = false;
  closeRail();
  loadSessions();
}

async function openSession(sessionId) {
  if (state.busy) return;
  closeRail();
  const response = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!response.ok) return;
  const { messages } = await response.json();
  state.sessionId = sessionId;
  $("#thread").replaceChildren();
  $("#empty").hidden = messages.length > 0;
  messages.forEach((m) => (m.role === "user" ? addUser(m.content) : addBot(m.content)));
  scrollToEnd(true);
  loadSessions();
}

/* ----------------------------------------------------------------- messages */

function scrollToEnd(force = false) {
  if (!force && !state.stickToBottom) return;
  const scroller = $("#scroller");
  scroller.scrollTop = scroller.scrollHeight;
}

$("#scroller").addEventListener("scroll", () => {
  const s = $("#scroller");
  state.stickToBottom = s.scrollHeight - s.scrollTop - s.clientHeight < TIMING.nearBottomPx;
});

// Draws the small set of formatting the assistant may use: paragraphs, "- " bullets,
// "1. " numbered steps and **bold**. Built from text nodes only, so nothing in a reply
// can inject markup.
function addInline(parent, text) {
  text.split(/(\*\*[^*\n]+\*\*)/).forEach((part) => {
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2);
      parent.append(strong);
    } else if (part) {
      parent.append(document.createTextNode(part));
    }
  });
}

function renderRich(element, text) {
  element.replaceChildren();
  const bullet = /^\s*(?:[-*\u2022])\s+(.*)$/;
  const numbered = /^\s*\d+[.)]\s+(.*)$/;
  let list = null;
  let listKind = "";
  let paragraph = [];

  const closeParagraph = () => {
    if (!paragraph.length) return;
    const p = document.createElement("p");
    addInline(p, paragraph.join(" "));
    element.append(p);
    paragraph = [];
  };
  const closeList = () => { list = null; listKind = ""; };

  String(text).split(/\r?\n/).forEach((line) => {
    const b = line.match(bullet);
    const n = b ? null : line.match(numbered);
    if (b || n) {
      closeParagraph();
      const kind = b ? "ul" : "ol";
      if (listKind !== kind) {
        list = document.createElement(kind);
        listKind = kind;
        element.append(list);
      }
      const li = document.createElement("li");
      addInline(li, (b || n)[1]);
      list.append(li);
    } else if (!line.trim()) {
      closeParagraph();
      closeList();
    } else {
      closeList();
      paragraph.push(line.trim());
    }
  });
  closeParagraph();
}

function addUser(text) {
  const el = document.createElement("div");
  el.className = "msg-user";
  el.textContent = text;
  $("#thread").append(el);
  return el;
}

function addBot(text, { error = false } = {}) {
  const row = document.createElement("div");
  row.className = "msg-bot" + (error ? " error" : "");
  const orb = document.createElement("div");
  orb.className = "orb";
  const letter = document.createElement("span");
  letter.className = "orb-letter";
  letter.textContent = state.config.bot_name.charAt(0);
  orb.append(letter);
  const body = document.createElement("div");
  body.className = "text";
  if (error) {
    body.textContent = text;
    body.setAttribute("role", "alert");
  } else {
    renderRich(body, text);
  }
  row.append(orb, body);
  $("#thread").append(row);
  return body;
}

function reveal(element, text) {
  renderRich(element, text);
  if (!reduceMotion) {
    element.classList.add("fade-in");
    element.addEventListener("animationend", () => element.classList.remove("fade-in"), { once: true });
  }
  scrollToEnd();
  return Promise.resolve();
}

function showStatus(label) {
  let row = $("#status-row");
  if (!row) {
    row = document.createElement("div");
    row.id = "status-row";
    row.className = "status-row";
    const text = document.createElement("span");
    text.className = "status-text";
    const bar = document.createElement("span");
    bar.className = "status-bar";
    row.append(text, bar);
    $("#thread").append(row);
  }
  row.querySelector(".status-text").textContent = `${label}`;
  $("#head-status").textContent = label;
  scrollToEnd();
}

function clearStatus() {
  const row = $("#status-row");
  if (row) row.remove();
}

/* --------------------------------------------------------------------- chat */

async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (chunk.startsWith("data: ")) {
        try { await onEvent(JSON.parse(chunk.slice(6))); } catch (error) { if (error instanceof SyntaxError) continue; throw error; }
      }
    }
  }
}

async function send(text) {
  const message = text.trim();
  if (!message || state.busy) return;

  $("#empty").hidden = true;
  addUser(message);
  state.stickToBottom = true;
  scrollToEnd(true);
  setBusy(true);
  showStatus(`${state.config.bot_name} is thinking`);

  let answered = false;
  try {
    const response = await api("/api/chat", {
      method: "POST",
      body: JSON.stringify({ session_id: state.sessionId, message }),
    });
    if (!response.ok) throw new Error(await errorText(response));

    await readEvents(response, async (event) => {
      if (event.type === "status") {
        showStatus(event.text);
      } else if (event.type === "answer") {
        clearStatus();
        answered = true;
        const body = addBot("");
        await reveal(body, event.text);
      } else if (event.type === "error") {
        clearStatus();
        answered = true;
        addBot(event.text, { error: true });
      }
    });
    if (!answered) addBot("No reply came back. Please try again.", { error: true });
  } catch (error) {
    clearStatus();
    addBot(error.message || "Something went wrong. Please try again.", { error: true });
  } finally {
    clearStatus();
    setBusy(false);
    loadSessions();
    $("#input").focus();
  }
}

/* ----------------------------------------------------------------- composer */

function renderChips() {
  const box = $("#chips");
  box.replaceChildren();
  (state.config.suggested_prompts || []).forEach((prompt) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = prompt;
    chip.addEventListener("click", () => send(prompt));
    box.append(chip);
  });
}

const input = $("#input");

function autosize() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

input.addEventListener("input", autosize);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});

$("#composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = input.value;
  input.value = "";
  autosize();
  send(text);
});

/* ------------------------------------------------------------- rail (mobile) */

function openRail() { $("#rail").classList.add("open"); $("#scrim").hidden = false; }
function closeRail() { $("#rail").classList.remove("open"); $("#scrim").hidden = true; }

$("#open-rail").addEventListener("click", openRail);
$("#scrim").addEventListener("click", closeRail);
$("#new-chat").addEventListener("click", () => { if (!state.busy) startNewChat(); });
$("#sign-out").addEventListener("click", signOut);

/* --------------------------------------------------------------------- boot */

async function boot() {
  initTheme();
  try {
    const response = await fetch("/api/config");
    state.config = await response.json();
  } catch {
    $("#login-tagline").textContent = "Cannot reach the server. Check that it is running.";
    $("#login").hidden = false;
    return;
  }
  applyBranding(state.config);

  const saved = tabStore.get(KEYS.token);
  if (saved) {
    state.token = saved;
    try {
      const response = await api("/api/me");
      if (response.ok) {
        const data = await response.json();
        state.user = data.user;
        state.greeting = data.greeting;
        showApp();
        return;
      }
    } catch { /* fall through to login */ }
    state.token = null;
    tabStore.del(KEYS.token);
  }
  showLogin();
}

boot();