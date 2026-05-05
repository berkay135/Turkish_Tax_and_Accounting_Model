const STORAGE_KEY = "vergiAsistani.chats.v1";
const SETTINGS_KEY = "vergiAsistani.settings.v2";
const SIDEBAR_KEY = "vergiAsistani.sidebarCollapsed.v1";

const defaultAssistantMessage =
  "Merhaba. LM Studio bağlantısı hazırsa sorunu yazabilirsin; yanıtlar 2026 güncel oranlar hafızası ile oluşturulur.";

const state = {
  chats: [],
  activeChatId: null,
  settings: {
    mode: "plain"
  },
  isSending: false
};

const elements = {
  appShell: document.querySelector("#appShell"),
  sidebar: document.querySelector("#sidebar"),
  sidebarToggle: document.querySelector("#sidebarToggle"),
  historyList: document.querySelector("#historyList"),
  newChatButton: document.querySelector("#newChatButton"),
  clearAllButton: document.querySelector("#clearAllButton"),
  exportButton: document.querySelector("#exportButton"),
  chatTitle: document.querySelector("#chatTitle"),
  messages: document.querySelector("#messages"),
  composer: document.querySelector("#composer"),
  messageInput: document.querySelector("#messageInput"),
  sendButton: document.querySelector("#sendButton"),
  settingsToggle: document.querySelector("#settingsToggle"),
  settingsPanel: document.querySelector("#settingsPanel"),
  modeSelect: document.querySelector("#modeSelect"),
  saveSettingsButton: document.querySelector("#saveSettingsButton")
};

function init() {
  loadSettings();
  loadChats();
  restoreSidebar();

  if (!state.chats.length) {
    createChat();
  } else {
    state.activeChatId = state.chats[0].id;
  }

  bindEvents();
  render();
}

function bindEvents() {
  elements.newChatButton.addEventListener("click", () => {
    createChat();
    render();
    closeSidebarOnMobile();
  });

  elements.clearAllButton.addEventListener("click", () => {
    if (!confirm("Tüm sohbet geçmişi silinsin mi?")) return;
    state.chats = [];
    createChat();
    saveChats();
    render();
  });

  elements.exportButton.addEventListener("click", exportActiveChat);

  elements.sidebarToggle.addEventListener("click", toggleSidebar);

  elements.settingsToggle.addEventListener("click", () => {
    const isOpen = elements.settingsPanel.classList.toggle("open");
    elements.settingsPanel.setAttribute("aria-hidden", String(!isOpen));
  });

  elements.saveSettingsButton.addEventListener("click", () => {
    state.settings.mode = elements.modeSelect.value;
    saveSettings();
    elements.settingsPanel.classList.remove("open");
    elements.settingsPanel.setAttribute("aria-hidden", "true");
  });

  elements.composer.addEventListener("submit", handleSubmit);
  elements.messageInput.addEventListener("input", resizeInput);

  elements.messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      elements.composer.requestSubmit();
    }
  });
}

function loadSettings() {
  const saved = readJson(SETTINGS_KEY);
  if (saved) {
    state.settings = { ...state.settings, ...saved };
  }

  elements.modeSelect.value = state.settings.mode;
}

function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
}

function loadChats() {
  state.chats = readJson(STORAGE_KEY) || [];
  let changed = false;

  state.chats.forEach((chat) => {
    chat.title = turkishifyUiText(chat.title);
    (chat.messages || []).forEach((message) => {
      const nextContent = turkishifyUiText(message.content || "");
      if (nextContent !== message.content) {
        message.content = nextContent;
        changed = true;
      }
    });
  });

  if (changed) {
    saveChats();
  }
}

function saveChats() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.chats));
}

function readJson(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

function restoreSidebar() {
  const isCollapsed = localStorage.getItem(SIDEBAR_KEY) === "true";
  elements.appShell.classList.toggle("sidebar-collapsed", isCollapsed);
}

function toggleSidebar() {
  if (window.innerWidth <= 860) {
    elements.sidebar.classList.toggle("open");
    return;
  }

  const isCollapsed = elements.appShell.classList.toggle("sidebar-collapsed");
  localStorage.setItem(SIDEBAR_KEY, String(isCollapsed));
}

function createChat() {
  const now = new Date().toISOString();
  const chat = {
    id: crypto.randomUUID(),
    title: "Yeni sohbet",
    createdAt: now,
    updatedAt: now,
    messages: [
      {
        role: "assistant",
        content: defaultAssistantMessage,
        createdAt: now
      }
    ]
  };

  state.chats.unshift(chat);
  state.activeChatId = chat.id;
  saveChats();
  return chat;
}

function getActiveChat() {
  return state.chats.find((chat) => chat.id === state.activeChatId);
}

function render() {
  renderHistory();
  renderMessages();
}

function renderHistory() {
  elements.historyList.innerHTML = "";

  state.chats.forEach((chat) => {
    const item = document.createElement("div");
    item.className = `history-item${chat.id === state.activeChatId ? " active" : ""}`;

    const selectButton = document.createElement("button");
    selectButton.className = "history-main";
    selectButton.type = "button";
    selectButton.addEventListener("click", () => {
      state.activeChatId = chat.id;
      render();
      closeSidebarOnMobile();
    });

    const text = document.createElement("span");
    text.innerHTML = `<span class="history-name">${escapeHtml(chat.title)}</span><span class="history-meta">${formatDate(chat.updatedAt)}</span>`;
    selectButton.appendChild(text);

    const deleteButton = document.createElement("button");
    deleteButton.className = "delete-chat";
    deleteButton.type = "button";
    deleteButton.setAttribute("aria-label", "Sohbeti sil");
    deleteButton.textContent = "×";
    deleteButton.addEventListener("click", () => deleteChat(chat.id));

    item.append(selectButton, deleteButton);
    elements.historyList.appendChild(item);
  });
}

function renderMessages() {
  const chat = getActiveChat();
  if (!chat) return;

  elements.chatTitle.textContent = chat.title;
  elements.messages.innerHTML = "";

  const visibleMessages = chat.messages || [];
  if (visibleMessages.length <= 1) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.innerHTML = `
      <h3>Vergi sorunu birlikte netleştirelim.</h3>
      <p>Python RAG API ve LM Studio açıkken sorular ChromaDB özelgeleriyle birlikte yerel modele gider.</p>
    `;
    elements.messages.appendChild(empty);
  }

  visibleMessages.forEach((message) => {
    elements.messages.appendChild(createMessageElement(message));
  });

  requestAnimationFrame(() => {
    elements.messages.scrollTop = elements.messages.scrollHeight;
  });
}

function createMessageElement(message) {
  const row = document.createElement("article");
  row.className = `message-row ${message.role}`;

  const bubble = document.createElement("div");
  bubble.className = `message${message.pending ? " pending" : ""}`;

  const role = document.createElement("div");
  role.className = "message-role";
  role.textContent = message.role === "user" ? "Siz" : "Vergi Asistanı";

  const text = document.createElement("div");
  text.className = "message-text";

  if (message.pending) {
    text.innerHTML = '<span class="typing"><span></span><span></span><span></span></span>';
  } else if (message.role === "assistant") {
    text.innerHTML = renderMarkdown(message.content);
  } else {
    text.textContent = message.content;
  }

  bubble.append(role, text);
  row.appendChild(bubble);
  return row;
}

async function handleSubmit(event) {
  event.preventDefault();
  const content = elements.messageInput.value.trim();
  if (!content || state.isSending) return;

  const chat = getActiveChat();
  const now = new Date().toISOString();

  chat.messages.push({ role: "user", content, createdAt: now });
  if (chat.title === "Yeni sohbet") {
    chat.title = createTitle(content);
  }
  chat.updatedAt = now;

  elements.messageInput.value = "";
  resizeInput();
  state.isSending = true;
  elements.sendButton.disabled = true;

  const pendingMessage = { role: "assistant", content: "", pending: true, createdAt: new Date().toISOString() };
  chat.messages.push(pendingMessage);
  saveChats();
  render();

  try {
    pendingMessage.pending = false;
    pendingMessage.content = await requestAssistantAnswer(chat);
  } catch (error) {
    pendingMessage.pending = false;
    pendingMessage.content = `Bağlantı hatası: ${error.message}`;
  } finally {
    chat.updatedAt = new Date().toISOString();
    state.isSending = false;
    elements.sendButton.disabled = false;
    saveChats();
    render();
    elements.messageInput.focus();
  }
}

async function requestAssistantAnswer(chat) {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      mode: state.settings.mode,
      messages: chat.messages.filter((message) => !message.pending)
    })
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `API ${response.status} döndü`);
  }

  const data = await response.json();
  return data.answer || "Model boş cevap döndü.";
}

function deleteChat(chatId) {
  state.chats = state.chats.filter((chat) => chat.id !== chatId);
  if (!state.chats.length) {
    createChat();
  } else if (state.activeChatId === chatId) {
    state.activeChatId = state.chats[0].id;
  }
  saveChats();
  render();
}

function exportActiveChat() {
  const chat = getActiveChat();
  if (!chat) return;

  const lines = [
    `Başlık: ${chat.title}`,
    `Tarih: ${formatDate(chat.createdAt)}`,
    "",
    ...chat.messages.map((message) => `${message.role === "user" ? "Siz" : "Vergi Asistanı"}: ${message.content}`)
  ];

  const blob = new Blob([lines.join("\n\n")], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${slugify(chat.title)}.txt`;
  link.click();
  URL.revokeObjectURL(url);
}

function turkishifyUiText(value) {
  return String(value)
    .replaceAll("Vergi Asistani", "Vergi Asistanı")
    .replaceAll("baglantisi", "bağlantısı")
    .replaceAll("hazirsa", "hazırsa")
    .replaceAll("guncel", "güncel")
    .replaceAll("hafizasi", "hafızası")
    .replaceAll("olusturulur", "oluşturulur")
    .replaceAll("netlestirelim", "netleştirelim")
    .replaceAll("server acik kalmali", "sunucusu açık kalmalı")
    .replaceAll("Arayuzu", "Arayüzü")
    .replaceAll("calistirdiginda", "çalıştırdığında")
    .replaceAll("dogrudan", "doğrudan")
    .replaceAll("Baglanti hatasi", "Bağlantı hatası")
    .replaceAll("Model bos cevap dondu", "Model boş cevap döndü")
    .replaceAll("API ", "API ");
}

function renderMarkdown(value) {
  let html = escapeHtml(String(value || ""));

  html = html.replace(/^#{1,6}\s+(.+)$/gm, '<strong class="markdown-heading">$1</strong>');
  html = html.replace(/\*\*([^*\n][^*\n]*?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/__([^_\n][^_\n]*?)__/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");

  return html;
}

function closeSidebarOnMobile() {
  if (window.innerWidth <= 860) {
    elements.sidebar.classList.remove("open");
  }
}

function resizeInput() {
  elements.messageInput.style.height = "auto";
  elements.messageInput.style.height = `${Math.min(Math.max(elements.messageInput.scrollHeight, 38), 108)}px`;
}

function createTitle(content) {
  return content.length > 38 ? `${content.slice(0, 38)}...` : content;
}

function formatDate(value) {
  return new Intl.DateTimeFormat("tr-TR", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit"
  }).format(new Date(value));
}

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function slugify(value) {
  return value
    .toLocaleLowerCase("tr-TR")
    .replaceAll("ı", "i")
    .replaceAll("ğ", "g")
    .replaceAll("ü", "u")
    .replaceAll("ş", "s")
    .replaceAll("ö", "o")
    .replaceAll("ç", "c")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 48) || "vergi-sohbeti";
}

init();
