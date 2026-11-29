/* Browser-owned conversations. Model text is rendered through text nodes only. */
const $ = (id) => document.getElementById(id);
const storageKey = "datalens.conversations.v1";
let conversations = [];
let activeId = null;
let controller = null;
let activeMessage = null;
try {
  const saved = JSON.parse(localStorage.getItem(storageKey) || "[]");
  if (Array.isArray(saved))
    conversations = saved.filter(
      (c) =>
        c &&
        typeof c.id === "string" &&
        typeof c.title === "string" &&
        Array.isArray(c.messages),
    );
} catch {
  $("status").textContent =
    "Historique indisponible. Une nouvelle session a été ouverte.";
}
const current = () => conversations.find((c) => c.id === activeId);
function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(conversations));
  } catch {
    setStatus(
      "Stockage du navigateur plein ou désactivé. Exportez la conversation.",
      true,
    );
  }
}
function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}
function newConversation() {
  if (controller) return;
  const c = {
    id: crypto.randomUUID(),
    title: "Nouvelle conversation",
    updated: new Date().toISOString(),
    messages: [],
    library: "all",
    strategy: "hybrid",
  };
  conversations.unshift(c);
  activeId = c.id;
  save();
  render();
  $("question").focus();
}
function renderSidebar() {
  $("conversations").replaceChildren();
  $("conversation-count").textContent = String(conversations.length);
  const query = $("search").value.toLocaleLowerCase();
  conversations
    .filter((c) => c.title.toLocaleLowerCase().includes(query))
    .forEach((c) => {
      const button = document.createElement("button");
      button.className = `conversation${c.id === activeId ? " active" : ""}`;
      button.textContent = c.title;
      button.title = c.title;
      button.disabled = !!controller;
      const time = document.createElement("small");
      time.textContent = new Date(c.updated).toLocaleDateString("fr-FR", {
        day: "numeric",
        month: "short",
      });
      button.append(time);
      button.onclick = () => {
        activeId = c.id;
        render();
        $("sidebar").classList.remove("open");
        $("menu").setAttribute("aria-expanded", "false");
      };
      $("conversations").append(button);
    });
}
function renderText(element, text, sources = []) {
  element.replaceChildren();
  const blocks = text.split("```");
  blocks.forEach((block, i) => {
    if (i % 2) {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = block.replace(/^[a-zA-Z0-9_+-]+\n/, "");
      pre.append(code);
      element.append(pre);
    } else {
      const p = document.createElement("p");
      block.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*|\[\d+\])/g).forEach((part) => {
        if (part.startsWith("`") && part.endsWith("`")) {
          const code = document.createElement("code");
          code.textContent = part.slice(1, -1);
          p.append(code);
          return;
        }
        if (part.startsWith("**") && part.endsWith("**")) {
          const strong = document.createElement("strong");
          strong.textContent = part.slice(2, -2);
          p.append(strong);
          return;
        }
        const label = /^\[(\d+)\]$/.exec(part);
        const source =
          label && sources.find((s) => s.label === Number(label[1]));
        if (source) {
          const button = document.createElement("button");
          button.className = "citation";
          button.textContent = part;
          button.title = source.section_path.join(" > ");
          button.onclick = () => {
            renderSources(sources);
            const card = $(`source-${source.label}`);
            card.open = true;
            card.scrollIntoView({ behavior: "smooth", block: "center" });
          };
          p.append(button);
        } else p.append(document.createTextNode(part));
      });
      element.append(p);
    }
  });
}
function renderSources(sources = []) {
  $("source-count").textContent = String(sources.length);
  $("sources").replaceChildren();
  if (!sources.length) {
    const box = document.createElement("div");
    box.className = "empty-sources";
    box.textContent = "Aucun passage retenu pour cette réponse.";
    $("sources").append(box);
    return;
  }
  for (const source of sources) {
    const card = document.createElement("details");
    card.className = "source";
    card.id = `source-${source.label}`;
    const summary = document.createElement("summary");
    summary.textContent = `[${source.label}] ${source.section_path.at(-1)}`;
    const link = document.createElement("a");
    link.textContent = `${source.library || "Documentation"} · Ouvrir la source`;
    try {
      const url = new URL(source.source_url);
      if (url.protocol === "https:") link.href = url.href;
    } catch {
      /* Omit invalid URLs. */
    }
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    const excerpt = document.createElement("p");
    excerpt.textContent = source.text;
    card.append(summary, link, excerpt);
    $("sources").append(card);
  }
}
function messageNode(message) {
  const article = document.createElement("article");
  article.className = `message ${message.role}`;
  const heading = document.createElement("div");
  heading.className = "message-heading";
  const avatar = document.createElement("span");
  avatar.className = "avatar";
  avatar.textContent = message.role === "user" ? "V" : "Dl";
  heading.append(
    avatar,
    document.createTextNode(message.role === "user" ? "Vous" : "DataLens"),
  );
  const body = document.createElement("div");
  body.className = "message-body";
  renderText(body, message.content || "", message.sources);
  article.append(heading, body);
  if (message.role === "assistant") {
    const meta = document.createElement("div");
    meta.className = "message-meta";
    meta.textContent = message.interrupted
      ? "Réponse interrompue · contenu incomplet"
      : message.error
        ? `Erreur : ${message.error}`
        : message.pending
          ? "En cours…"
          : [
              message.abstained
                ? "Preuves insuffisantes"
                : message.citations_valid
                  ? "Citations présentes · exactitude à vérifier"
                  : "Réponse sans citations vérifiées",
              message.truncated ? "Limite de longueur atteinte" : "",
              message.seconds != null ? `${message.seconds.toFixed(1)} s` : "",
            ]
              .filter(Boolean)
              .join(" · ");
    const actions = document.createElement("div");
    actions.className = "message-actions";
    const copy = document.createElement("button");
    copy.textContent = "Copier";
    copy.onclick = async () => {
      try {
        await navigator.clipboard.writeText(message.content);
        copy.textContent = "Copié";
      } catch {
        setStatus("La copie est indisponible. Utilisez Exporter.", true);
      }
    };
    const view = document.createElement("button");
    view.textContent = `${(message.sources || []).length} sources`;
    view.onclick = () => renderSources(message.sources);
    actions.append(copy, view);
    article.append(meta, actions);
  }
  return article;
}
function renderMessages() {
  const c = current();
  $("welcome").hidden = !!c?.messages.length;
  $("messages").replaceChildren();
  for (const m of c?.messages || []) $("messages").append(messageNode(m));
}
function render() {
  const c = current();
  renderSidebar();
  renderMessages();
  $("chat-title").textContent = c?.title || "Nouvelle conversation";
  $("library").value = c?.library || "all";
  $("strategy").value = c?.strategy || "hybrid";
  const latest = c?.messages.filter((m) => m.role === "assistant").at(-1);
  renderSources(latest?.sources);
  $("trace").textContent = latest?.trace || "Aucune recherche effectuée.";
  ["rename", "delete", "export"].forEach(
    (id) => ($(id).disabled = !c || !!controller),
  );
  setStatus("");
}
function busy(value) {
  [
    "send",
    "new-chat",
    "rename",
    "delete",
    "export",
    "library",
    "strategy",
  ].forEach((id) => ($(id).disabled = value));
  $("stop").hidden = !value;
  $("question").disabled = value;
  document.querySelectorAll("[data-question]").forEach((button) => {
    button.disabled = value;
  });
  renderSidebar();
}
function scrollBottom() {
  const box = $("chat-scroll");
  box.scrollTop = box.scrollHeight;
}
$("composer").onsubmit = async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || controller) return;
  const library = $("library").value;
  const strategy = $("strategy").value;
  if (!current()) newConversation();
  const c = current();
  c.library = library;
  c.strategy = strategy;
  const history = c.messages
    .filter((m) => !m.error && !m.interrupted && !m.pending)
    .slice(-12)
    .map(({ role, content }) => ({ role, content }));
  if (!c.messages.length) c.title = question.slice(0, 65);
  c.messages.push({ role: "user", content: question });
  const answer = { role: "assistant", content: "", sources: [], pending: true };
  c.messages.push(answer);
  activeMessage = answer;
  c.updated = new Date().toISOString();
  $("question").value = "";
  controller = new AbortController();
  render();
  busy(true);
  save();
  scrollBottom();
  let completed = false;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question,
        history,
        library: c.library,
        strategy: c.strategy,
      }),
    });
    if (!response.ok) {
      const error = await response.json();
      throw new Error(
        typeof error.detail === "string"
          ? error.detail
          : "La requête a été refusée.",
      );
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const consume = (line) => {
      if (!line.trim()) return;
      const item = JSON.parse(line);
      if (item.type === "status") setStatus(item.text);
      if (item.type === "retrieval") {
        answer.trace = `${item.count} passages trouvés en ${item.seconds} s. Requête : ${item.query}`;
        $("trace").textContent = answer.trace;
      }
      if (item.type === "sources") {
        answer.sources = item.sources;
        renderSources(item.sources);
      }
      if (item.type === "token") {
        const box = $("chat-scroll");
        const nearBottom =
          box.scrollHeight - box.scrollTop - box.clientHeight < 140;
        answer.content += item.text;
        const body =
          $("messages").lastElementChild.querySelector(".message-body");
        renderText(body, answer.content, answer.sources);
        setStatus("Rédaction en cours…");
        if (nearBottom) scrollBottom();
      }
      if (item.type === "done") {
        Object.assign(answer, item, { content: item.answer, pending: false });
        completed = true;
      }
      if (item.type === "error") throw new Error(item.text);
    };
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      lines.forEach(consume);
      if (done) {
        if (buffer.trim()) consume(buffer);
        break;
      }
    }
    if (!completed)
      throw new Error("Connexion interrompue avant la fin de la réponse.");
    setStatus(
      answer.abstained
        ? "La documentation ne suffit pas pour répondre."
        : "Réponse terminée.",
    );
  } catch (error) {
    if (error.name === "AbortError") {
      answer.interrupted = true;
      setStatus(
        "Génération arrêtée. Le modèle termine la requête en cours avant de se libérer.",
      );
    } else {
      answer.error = error.message;
      setStatus(error.message, true);
    }
  } finally {
    answer.pending = false;
    controller = null;
    activeMessage = null;
    save();
    renderMessages();
    busy(false);
    $("question").focus();
  }
};
$("stop").onclick = () => controller?.abort();
$("question").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
};
$("new-chat").onclick = newConversation;
$("search").oninput = renderSidebar;
$("menu").onclick = () => {
  const open = $("sidebar").classList.toggle("open");
  $("menu").setAttribute("aria-expanded", String(open));
};
document.querySelectorAll("[data-question]").forEach(
  (button) =>
    (button.onclick = () => {
      if (controller) return;
      $("question").value = button.dataset.question;
      $("composer").requestSubmit();
    }),
);
["library", "strategy"].forEach(
  (id) =>
    ($(id).onchange = () => {
      if (current()) {
        current()[id] = $(id).value;
        save();
      }
    }),
);
function askDialog(title, copy, value, callback) {
  $("dialog-title").textContent = title;
  $("dialog-copy").textContent = copy;
  $("dialog-input").hidden = value === null;
  $("dialog-input").value = value || "";
  $("dialog").returnValue = "";
  $("dialog").onclose = () => {
    if ($("dialog").returnValue === "confirm")
      callback($("dialog-input").value.trim());
  };
  $("dialog").showModal();
}
$("rename").onclick = () =>
  askDialog(
    "Renommer la conversation",
    "Choisissez un nom pour la retrouver facilement.",
    current().title,
    (value) => {
      if (value) {
        current().title = value;
        save();
        render();
      }
    },
  );
$("delete").onclick = () =>
  askDialog(
    "Supprimer la conversation ?",
    "Cette conversation sera supprimée de ce navigateur.",
    null,
    () => {
      conversations = conversations.filter((c) => c.id !== activeId);
      activeId = conversations[0]?.id || null;
      save();
      render();
    },
  );
$("export").onclick = () => {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(current(), null, 2)], {
      type: "application/json",
    }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = `datalens-${current().id}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
async function health() {
  try {
    const r = await fetch("/api/health");
    if (!r.ok) throw new Error();
    const h = await r.json();
    $("model").textContent = h.model;
    $("health").textContent = h.ready
      ? h.busy
        ? "Génération en cours"
        : "Prêt · inférence locale"
      : !h.ollama
        ? "Ollama ou modèle indisponible"
        : "Index à construire";
  } catch {
    $("health").textContent = "Serveur indisponible";
  }
}
for (const c of conversations)
  for (const m of c.messages)
    if (m.pending) {
      m.pending = false;
      m.interrupted = true;
    }
activeId = conversations[0]?.id || null;
render();
health();
setInterval(health, 15000);
window.addEventListener("beforeunload", () => {
  if (activeMessage) {
    activeMessage.pending = false;
    activeMessage.interrupted = true;
    save();
    controller?.abort();
  }
});
