const messages = document.getElementById("messages");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const send = document.getElementById("send");
const newChat = document.getElementById("new-chat");
const greeting = messages.firstElementChild.cloneNode(true);

// The thread id lives in localStorage so a page reload continues the same chat.
let threadId = localStorage.getItem("threadId");

// Render the small markdown subset the assistant uses (paragraphs, "- " lists,
// **bold**) by creating DOM nodes. Text only ever goes in through textContent,
// never innerHTML, so model output can't inject markup or scripts.
function inline(parent, line) {
  line.split(/\*\*(.+?)\*\*/).forEach((part, i) => {
    if (!part) return;
    // split() with a capture group alternates: even = plain text, odd = bold text.
    const node = i % 2 ? document.createElement("strong") : document.createTextNode(part);
    if (i % 2) node.textContent = part;
    parent.append(node);
  });
}

function renderMarkdown(parent, text) {
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const bullet = line.match(/^[-*]\s+(.*)/);
    if (bullet) {
      list ??= parent.appendChild(document.createElement("ul"));
      inline(list.appendChild(document.createElement("li")), bullet[1]);
      continue;
    }
    list = null;
    if (line) inline(parent.appendChild(document.createElement("p")), line);
  }
}

function addMessage(text, kind, withImage = false) {
  const item = document.createElement("li");
  item.className = `msg ${kind}`;
  if (kind === "bot") renderMarkdown(item, text);
  else item.textContent = text; // textContent, never innerHTML: never trust message text
  if (withImage) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = "Image attached";
    item.append(tag);
  }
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

// ---- image attachment (receipt or screenshot), sent as base64 in the JSON body
const MAX_IMAGE_BYTES = 3 * 1024 * 1024; // same limit as the server
const fileInput = document.getElementById("file");
const attachment = document.getElementById("attachment");
const attachmentName = document.getElementById("attachment-name");
const attachmentPreview = document.getElementById("attachment-preview");
let attached = null; // { mime_type, data } once a file is chosen

function clearAttachment() {
  attached = null;
  fileInput.value = "";
  attachment.hidden = true;
  attachmentPreview.removeAttribute("src");
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  if (file.size > MAX_IMAGE_BYTES) {
    clearAttachment();
    addMessage("That image is larger than 3 MB. Please attach a smaller one.", "notice");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    // reader.result is a data URL ("data:image/png;base64,...."); the API wants the parts.
    const [header, data] = reader.result.split(",");
    attached = { mime_type: header.slice(5, header.indexOf(";")), data };
    attachmentPreview.src = reader.result;
    attachmentName.textContent = file.name;
    attachment.hidden = false;
    input.focus();
  };
  reader.readAsDataURL(file);
});

document.getElementById("attachment-remove").addEventListener("click", clearAttachment);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  // Enter calls requestSubmit(), which ignores the disabled Send button: without
  // this guard a second Enter would send while the first message is still running.
  if (send.disabled) return;
  const text = input.value.trim();
  if (!text) return;
  const image = attached;
  addMessage(text, "user", Boolean(image));
  input.value = "";
  clearAttachment();
  send.disabled = true;
  const typing = addMessage("Riff is typing…", "bot pending");
  if (!threadId) {
    // Made here, before sending: if the server dies mid-reply the page still knows
    // the thread, and loading its history recovers a pending approval. (Not
    // crypto.randomUUID: that needs HTTPS, and a demo may run on plain http.)
    threadId = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
    localStorage.setItem("threadId", threadId);
  }
  try {
    const data = await api("/api/chat", { message: text, thread_id: threadId, image });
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
  for (const message of history.messages) addMessage(message.text, kinds[message.role] || "bot", message.image);
}

async function loadHistory() {
  if (!threadId) return;
  const history = await fetchHistory();
  if (!history) return;
  renderHistory(history);
  if (history.status !== "idle") waitForApproval();
}

// While a refund or email waits for a support rep, the thread is locked. Poll
// every few seconds until the thread is "idle": not just until the rep decided
// ("processing" means the assistant is still writing its answer to the decision).
let waiting = null;
function waitForApproval() {
  if (waiting) return;
  const notice = addMessage("Waiting for a support rep to review your request…", "notice");
  input.disabled = send.disabled = true;
  const pollingThread = threadId;
  waiting = setInterval(async () => {
    if (threadId !== pollingThread) return stopWaiting(notice); // user started a new chat
    const history = await fetchHistory();
    if (history && history.status === "idle") {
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
