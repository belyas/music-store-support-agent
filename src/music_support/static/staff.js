const cards = document.getElementById("cards");
const count = document.getElementById("count");
const empty = document.getElementById("empty");
const live = document.getElementById("live");
const cardTemplate = document.getElementById("card-template");
const actionTemplate = document.getElementById("action-template");
let events = null;

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

function updateCount() {
  const n = cards.children.length;
  count.textContent = n;
  empty.hidden = n > 0;
}

function badge(text) {
  const span = document.createElement("span");
  span.className = `badge ${text}`;
  span.textContent = text;
  return span;
}

function renderAction(action, index) {
  const node = actionTemplate.content.firstElementChild.cloneNode(true);
  node.querySelector(".action-name").textContent = action.name.replace("_", " ");
  const args = node.querySelector(".args");
  const original = JSON.stringify(action.args, null, 2);
  args.value = original;
  const reasonLabel = node.querySelector(".reason-label");
  // All three radios of one action share one name, so choosing one unchecks the
  // others. The random part keeps groups of different cards apart.
  const group = `decision-${index}-${crypto.randomUUID()}`;
  for (const radio of node.querySelectorAll("input[type=radio]")) {
    radio.name = group;
    radio.addEventListener("change", () => {
      args.readOnly = radio.value !== "edit";
      // Approve and Reject act on the original arguments, so show exactly those:
      // edits typed under "Edit" must not stay on screen once Edit is unselected.
      if (radio.value !== "edit") args.value = original;
      reasonLabel.hidden = radio.value !== "reject";
    });
  }
  return node;
}

function renderCard(approval) {
  if (document.getElementById(`approval-${approval.approval_id}`)) return; // already shown
  const card = cardTemplate.content.firstElementChild.cloneNode(true);
  card.id = `approval-${approval.approval_id}`;
  card.querySelector(".customer").textContent = approval.context.name;
  card.querySelector("time").textContent = new Date(approval.created_at).toLocaleString();
  const triage = approval.triage || {};
  const badges = card.querySelector(".badges");
  for (const value of [triage.category, triage.urgency, triage.sentiment].filter(Boolean)) badges.append(badge(value));
  card.querySelector(".summary").textContent = triage.summary || "";

  const list = card.querySelector(".actions-list");
  approval.actions.forEach((action, i) => list.append(renderAction(action, i)));
  if (approval.decisions) {
    // A rep already decided and the run stopped before the action finished. The
    // decision can't change now; submitting only finishes it.
    const kinds = approval.decisions.map((d) => d.type).join(", ");
    card.querySelector(".summary").textContent =
      `Already decided (${kinds}), but it didn't finish. Submit to finish it.`;
    for (const choices of list.querySelectorAll(".choices")) choices.hidden = true;
    card.querySelector("button[type=submit]").textContent = "Finish";
  }

  const form = card.querySelector(".decision");
  const error = card.querySelector(".form-error");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    error.textContent = "";
    let decisions;
    try {
      decisions = [...list.children].map((fieldset) => {
        const type = fieldset.querySelector("input[type=radio]:checked").value;
        if (type === "edit") return { type, args: JSON.parse(fieldset.querySelector(".args").value) };
        if (type === "reject") return { type, message: fieldset.querySelector(".reason").value || null };
        return { type };
      });
    } catch {
      error.textContent = "The edited arguments are not valid JSON.";
      return;
    }
    const button = form.querySelector("button");
    button.disabled = true;
    try {
      const result = await request(`/api/staff/approvals/${approval.approval_id}`, {
        method: "POST",
        body: JSON.stringify({ decisions }),
      });
      card.classList.add("done");
      card.querySelector(".summary").textContent = `Assistant replied: ${result.reply}`;
      form.remove();
      setTimeout(() => { card.remove(); updateCount(); }, 4000);
    } catch (err) {
      error.textContent = err.message;
      button.disabled = false;
    }
  });

  cards.append(card);
  updateCount();
}

const QUEUE_REFRESH_MS = 30_000;
let refreshTimer = null;

// Show what is open right now: add new cards, drop ones no longer open (another
// rep took them). Cards this rep is submitting or just finished are left alone.
async function refreshQueue() {
  let open;
  try {
    open = await request("/api/staff/approvals");
  } catch {
    return; // offline or signed out; the next tick or the events handle it
  }
  const ids = new Set(open.map((a) => `approval-${a.approval_id}`));
  for (const card of [...cards.children]) {
    const busy = card.classList.contains("done") || card.querySelector("button[type=submit]")?.disabled;
    if (!ids.has(card.id) && !busy) card.remove();
  }
  for (const approval of open) renderCard(approval);
  updateCount();
}

function connectEvents() {
  // EventSource reconnects by itself after network drops; the server's
  // "retry:" line sets the delay. Refreshing the list on (re)connect covers
  // anything published while we were disconnected.
  events = new EventSource("/api/staff/events");
  events.onopen = () => {
    live.dataset.state = "live";
    live.textContent = "live";
    refreshQueue();
  };
  // Events only cover changes someone makes. A claim whose lease runs out (a rep's
  // server died mid-decision) reopens silently, so reload the queue now and then.
  refreshTimer = setInterval(refreshQueue, QUEUE_REFRESH_MS);
  // The server ends the stream with this event once the session is gone.
  events.addEventListener("signed-out", () => {
    events.close();
    events = null;
    clearInterval(refreshTimer);
    cards.replaceChildren();
    updateCount();
    show({ role: "guest" });
  });
  events.onerror = () => {
    live.dataset.state = "offline";
    live.textContent = "reconnecting…";
  };
  events.onmessage = (message) => {
    const { event, approval } = JSON.parse(message.data);
    if (event === "created") renderCard(approval);
    if (event === "resolved") {
      const card = document.getElementById(`approval-${approval.approval_id}`);
      if (card && !card.classList.contains("done")) { card.remove(); updateCount(); }
    }
  };
}

// ---- sign in
const signin = document.getElementById("signin");
const queue = document.getElementById("queue");
const who = document.getElementById("who");
const signOut = document.getElementById("sign-out");
const loginForm = document.getElementById("login-form");

function show(me) {
  const isRep = me.role === "rep";
  signin.hidden = isRep;
  queue.hidden = !isRep;
  signOut.hidden = !isRep;
  who.textContent = isRep ? me.name : "";
  if (isRep && !events) connectEvents();
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(loginForm);
  const error = document.getElementById("login-error");
  try {
    const me = await request("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email: form.get("email"), account_number: Number(form.get("account_number")) }),
    });
    if (me.role !== "rep") throw new Error("This console is for support staff only.");
    show(me);
  } catch (err) {
    error.textContent = err.message;
  }
});

signOut.addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  events?.close();
  events = null;
  clearInterval(refreshTimer);
  cards.replaceChildren();
  show({ role: "guest" });
});

request("/api/auth/me").then(show);
