// Conversations are kept in this browser and nowhere else. That is the whole
// storage story: no account, no sync, no upload.

const KEY = 'minicpmv.web.conversations.v1';
const MAX_CONVERSATIONS = 60;

const uid = () => Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);

export function loadConversations() {
  try {
    const raw = localStorage.getItem(KEY);
    const list = raw ? JSON.parse(raw) : [];
    return Array.isArray(list) ? list.filter(isConversation) : [];
  } catch {
    return [];
  }
}

function isConversation(c) {
  return c && typeof c.id === 'string' && Array.isArray(c.messages);
}

export function saveConversations(list) {
  const trimmed = list
    .slice()
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_CONVERSATIONS);
  try {
    localStorage.setItem(KEY, JSON.stringify(trimmed));
    return true;
  } catch {
    // Quota: drop the oldest half and try once more, so a long history never
    // takes the current conversation down with it.
    try {
      localStorage.setItem(KEY, JSON.stringify(trimmed.slice(0, Math.max(1, trimmed.length >> 1))));
      return true;
    } catch {
      return false;
    }
  }
}

export function createConversation() {
  const now = Date.now();
  return { id: uid(), title: '', createdAt: now, updatedAt: now, messages: [] };
}

export function newMessage(role, text, extra = {}) {
  return { id: uid(), role, text, ...extra };
}

/** The first thing you said is the name of the thread, like every chat app. */
export function titleFrom(messages) {
  const first = messages.find(m => m.role === 'user' && (m.text || '').trim());
  if (!first) return messages.length ? '图片对话' : '';
  const text = first.text.replace(/\s+/g, ' ').trim();
  return text.length > 28 ? `${text.slice(0, 28)}…` : text;
}

export function formatWhen(ts) {
  const then = new Date(ts);
  const now = new Date();
  const sameDay = then.toDateString() === now.toDateString();
  if (sameDay) {
    return `今天 ${String(then.getHours()).padStart(2, '0')}:${String(then.getMinutes()).padStart(2, '0')}`;
  }
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  if (then.toDateString() === yesterday.toDateString()) return '昨天';
  if (then.getFullYear() === now.getFullYear()) return `${then.getMonth() + 1} 月 ${then.getDate()} 日`;
  return `${then.getFullYear()}/${then.getMonth() + 1}/${then.getDate()}`;
}
