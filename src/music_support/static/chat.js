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
  } catch (error) {
    typing.remove();
    addMessage(error.message, "error");
  } finally {
    send.disabled = false;
    input.focus();
  }
});

// Enter sends, Shift+Enter adds a new line.
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

async function loadHistory() {
  if (!threadId) return;
  const response = await fetch(`/api/chat/${encodeURIComponent(threadId)}/history`);
  if (!response.ok) return;
  for (const message of await response.json()) {
    addMessage(message.text, message.role === "user" ? "user" : "bot");
  }
}

newChat.addEventListener("click", () => {
  threadId = null;
  localStorage.removeItem("threadId");
  messages.replaceChildren(greeting.cloneNode(true));
  input.focus();
});

loadHistory();
