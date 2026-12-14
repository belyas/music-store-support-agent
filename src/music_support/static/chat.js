const messages = document.getElementById("messages");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const send = document.getElementById("send");
const newChat = document.getElementById("new-chat");
const greeting = messages.firstElementChild.cloneNode(true);

// The thread id lives in localStorage so a page reload continues the same chat.
let threadId = localStorage.getItem("threadId");

function addMessage(text, kind) {
  const item = document.createElement("li");
  item.className = `msg ${kind}`;
  item.textContent = text; // textContent, never innerHTML: model output is untrusted
  messages.append(item);
  messages.scrollTop = messages.scrollHeight;
  return item;
}

async function api(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  addMessage(text, "user");
  input.value = "";
  send.disabled = true;
  const typing = addMessage("Riff is typing…", "bot pending");
  try {
    const data = await api("/api/chat", { message: text, thread_id: threadId });
    threadId = data.thread_id;
    localStorage.setItem("threadId", threadId);
    typing.remove();
    addMessage(data.reply, "bot");
    if (data.pending_approval) waitForApproval();
  } catch (error) {
    typing.remove();
    addMessage(error.message, "error");
  } finally {
    if (!waiting) {
      send.disabled = false;
      input.focus();
    }
  }
});

// Enter sends, Shift+Enter adds a new line.
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

async function fetchHistory() {
  const response = await fetch(`/api/chat/${encodeURIComponent(threadId)}/history`);
  return response.ok ? response.json() : null;
}

function renderHistory(history) {
  messages.replaceChildren(greeting.cloneNode(true));
  const kinds = { user: "user", assistant: "bot", summary: "notice" };
  for (const message of history.messages) addMessage(message.text, kinds[message.role] || "bot");
}

async function loadHistory() {
  if (!threadId) return;
  const history = await fetchHistory();
  if (!history) return;
  renderHistory(history);
  if (history.pending_approval) waitForApproval();
}

// While a refund or email waits for a support rep, the thread is locked. Poll
// every few seconds and show the assistant's answer once the rep has decided.
let waiting = null;
function waitForApproval() {
  if (waiting) return;
  const notice = addMessage("Waiting for a support rep to review your request…", "notice");
  input.disabled = send.disabled = true;
  const pollingThread = threadId;
  waiting = setInterval(async () => {
    if (threadId !== pollingThread) return stopWaiting(notice); // user started a new chat
    const history = await fetchHistory();
    if (history && !history.pending_approval) {
      stopWaiting(notice);
      renderHistory(history);
    }
  }, 3000);
}

function stopWaiting(notice) {
  clearInterval(waiting);
  waiting = null;
  notice.remove();
  input.disabled = send.disabled = false;
}

function startNewChat() {
  threadId = null;
  localStorage.removeItem("threadId");
  messages.replaceChildren(greeting.cloneNode(true));
}

newChat.addEventListener("click", () => {
  startNewChat();
  input.focus();
});

// ---- sign in / sign out
const who = document.getElementById("who");
const signIn = document.getElementById("sign-in");
const signOut = document.getElementById("sign-out");
const dialog = document.getElementById("login-dialog");
const loginForm = document.getElementById("login-form");
const loginError = document.getElementById("login-error");

function showUser(me) {
  const signedIn = me.role !== "guest";
  who.textContent = signedIn ? `${me.name}${me.role === "rep" ? " (support rep)" : ""}` : "";
  signIn.hidden = signedIn;
  signOut.hidden = !signedIn;
}

signIn.addEventListener("click", () => {
  loginError.textContent = "";
  dialog.showModal();
});
document.getElementById("login-cancel").addEventListener("click", () => dialog.close());

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(loginForm);
  try {
    const me = await api("/api/auth/login", {
      email: form.get("email"),
      account_number: Number(form.get("account_number")),
    });
    dialog.close();
    loginForm.reset();
    showUser(me);
    // Chats belong to whoever started them, so signing in starts a fresh one.
    startNewChat();
    addMessage(`Welcome back, ${me.name.split(" ")[0]}! How can I help with your account?`, "bot");
  } catch (error) {
    loginError.textContent = error.message;
  }
});

signOut.addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  showUser({ role: "guest" });
  startNewChat();
});

async function init() {
  const me = await (await fetch("/api/auth/me")).json();
  showUser(me);
  await loadHistory();
}

init();
