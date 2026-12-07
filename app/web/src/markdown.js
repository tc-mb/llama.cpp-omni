// A small Markdown reader for model output.
//
// Deliberately not a library: the model writes short answers with bold, lists,
// the occasional table-free block of code, and links. Everything is escaped before
// it is turned into markup, so a reply cannot inject HTML into the page.

const ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const esc = s => s.replace(/[&<>"]/g, c => ESCAPES[c]);

const SAFE_URL = /^https?:\/\//i;

function inline(text) {
  // Inline code first: what is inside must not be read as emphasis.
  const codes = [];
  let out = esc(text).replace(/`([^`\n]+)`/g, (_, code) => {
    codes.push(code);
    return `\u0000${codes.length - 1}\u0000`;
  });

  out = out
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(（])\*([^*\n]+)\*/g, '$1<em>$2</em>')
    .replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (match, label, url) =>
      SAFE_URL.test(url)
        ? `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
        : match);

  return out.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
}

const HEADING = /^(#{1,4})\s+(.*)$/;
const BULLET = /^\s*[-*+]\s+(.*)$/;
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;
const FENCE = /^\s*```(\w*)\s*$/;
const RULE = /^\s*([-*_])\1{2,}\s*$/;

export function toHtml(markdown) {
  const lines = String(markdown ?? '').replace(/\r\n?/g, '\n').split('\n');
  const html = [];
  let paragraph = [];
  let list = null;   // 'ul' | 'ol'
  let listItems = [];
  let quote = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    html.push(`<p>${inline(paragraph.join('\n')).replace(/\n/g, '<br>')}</p>`);
    paragraph = [];
  };

  const flushList = () => {
    if (!list) return;
    html.push(`<${list}>${listItems.join('')}</${list}>`);
    list = null;
    listItems = [];
  };

  const flushQuote = () => {
    if (!quote.length) return;
    html.push(`<blockquote>${inline(quote.join(' '))}</blockquote>`);
    quote = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    const fence = line.match(FENCE);
    if (fence) {
      flushParagraph(); flushList(); flushQuote();
      const body = [];
      i++;
      // An unterminated fence is normal mid-stream: show what has arrived so far.
      while (i < lines.length && !FENCE.test(lines[i])) body.push(lines[i++]);
      html.push(`<pre><code>${esc(body.join('\n'))}</code></pre>`);
      continue;
    }

    if (!line.trim()) {
      flushParagraph(); flushList(); flushQuote();
      continue;
    }

    const heading = line.match(HEADING);
    if (heading) {
      flushParagraph(); flushList(); flushQuote();
      const level = Math.min(3, heading[1].length);
      html.push(`<h${level}>${inline(heading[2])}</h${level}>`);
      continue;
    }

    if (RULE.test(line)) {
      flushParagraph(); flushList(); flushQuote();
      continue;
    }

    if (BULLET.test(line) || NUMBERED.test(line)) {
      flushParagraph(); flushQuote();
      const kind = BULLET.test(line) ? 'ul' : 'ol';
      if (list && list !== kind) flushList();
      list = kind;
      listItems.push(`<li>${inline(line.replace(BULLET, '$1').replace(NUMBERED, '$1'))}</li>`);
      continue;
    }

    if (line.startsWith('>')) {
      flushParagraph(); flushList();
      quote.push(line.replace(/^>\s?/, ''));
      continue;
    }

    flushList(); flushQuote();
    paragraph.push(line);
  }

  flushParagraph(); flushList(); flushQuote();
  return html.join('');
}
