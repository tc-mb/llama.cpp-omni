// Local development server.
//
//   node serve.mjs [port]        default 8787
//
// Why it exists at all: the engine needs `crossOriginIsolated`, which means the
// response must carry COOP/COEP. A static host (GitHub Pages) cannot set them, so
// the page falls back to the Service Worker in sw.js; locally we just send them.
//
// It also serves ./models/ so a downloaded GGUF can be tested without the CDN, and
// supports Range requests so the browser streams the weights instead of buffering
// 1.6 GB first.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const MODELS = path.join(ROOT, 'models');
const PORT = Number(process.argv[2] ?? process.env.PORT ?? 8787);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.txt': 'text/plain; charset=utf-8',
  '.gguf': 'application/octet-stream',
  '.ico': 'image/x-icon',
};

// wasm, images and gguf are already compressed; everything textual is not.
const COMPRESSIBLE = new Set(['.html', '.js', '.mjs', '.css', '.json', '.svg', '.txt']);

const headers = (extra = {}) => ({
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'cross-origin',
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': '*',
  'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
  'Cache-Control': 'no-cache',
  ...extra,
});

function notFound(res) {
  res.writeHead(404, headers({ 'Content-Type': 'text/plain; charset=utf-8' }));
  res.end('404 Not Found');
}

function safeJoin(root, urlPath) {
  const target = path.resolve(root, '.' + decodeURIComponent(urlPath).replace(/\\/g, '/'));
  const rel = path.relative(root, target);
  if (rel.startsWith('..') || path.isAbsolute(rel)) return null;
  return target;
}

function serveFile(req, res, absPath) {
  let stat;
  try {
    stat = fs.statSync(absPath);
    if (stat.isDirectory()) {
      absPath = path.join(absPath, 'index.html');
      stat = fs.statSync(absPath);
    }
  } catch {
    return notFound(res);
  }

  const ext = path.extname(absPath).toLowerCase();
  const base = headers({
    'Content-Type': MIME[ext] ?? 'application/octet-stream',
    'Accept-Ranges': 'bytes',
    'Last-Modified': stat.mtime.toUTCString(),
    ETag: `W/"${stat.size}-${Number(stat.mtime)}"`,
  });

  // Byte ranges matter for the weights: the loader seeks rather than buffers.
  const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range?.trim() ?? '');
  if (range) {
    let start = range[1] === '' ? null : Number(range[1]);
    let end = range[2] === '' ? null : Number(range[2]);
    if (start === null && end !== null) { start = Math.max(0, stat.size - end); end = stat.size - 1; }
    else if (start !== null && end === null) end = stat.size - 1;
    if (start === null) start = 0;
    if (end === null || end >= stat.size) end = stat.size - 1;

    if (start > end || start >= stat.size) {
      res.writeHead(416, headers({ 'Content-Range': `bytes */${stat.size}` }));
      return res.end();
    }

    base['Content-Range'] = `bytes ${start}-${end}/${stat.size}`;
    base['Content-Length'] = String(end - start + 1);
    res.writeHead(206, base);
    if (req.method === 'HEAD') return res.end();
    return fs.createReadStream(absPath, { start, end }).pipe(res);
  }

  base['Content-Length'] = String(stat.size);
  if (req.method === 'HEAD') {
    res.writeHead(200, base);
    return res.end();
  }

  // Never gzip a ranged response: the offsets would no longer be byte offsets.
  if (COMPRESSIBLE.has(ext) && stat.size >= 1024 && /\bgzip\b/.test(req.headers['accept-encoding'] ?? '')) {
    delete base['Content-Length'];
    base['Content-Encoding'] = 'gzip';
    base.Vary = 'Accept-Encoding';
    res.writeHead(200, base);
    return fs.createReadStream(absPath).pipe(zlib.createGzip()).pipe(res);
  }

  res.writeHead(200, base);
  return fs.createReadStream(absPath).pipe(res);
}

const server = http.createServer((req, res) => {
  if (req.method === 'OPTIONS') {
    res.writeHead(204, headers());
    return res.end();
  }
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, headers());
    return res.end('Method Not Allowed');
  }

  const urlPath = (req.url ?? '/').split('?')[0];

  if (urlPath.startsWith('/models/')) {
    const abs = safeJoin(MODELS, urlPath.slice('/models'.length));
    return abs ? serveFile(req, res, abs) : notFound(res);
  }

  // The page discovers local weights through this, so a developer never picks a file.
  if (urlPath === '/__models') {
    let names = [];
    try { names = fs.readdirSync(MODELS).filter(n => n.toLowerCase().endsWith('.gguf')); } catch { /* no models dir */ }
    const body = JSON.stringify(names.map(name => ({
      name,
      url: `/models/${encodeURIComponent(name)}`,
      bytes: fs.statSync(path.join(MODELS, name)).size,
    })));
    res.writeHead(200, headers({ 'Content-Type': 'application/json; charset=utf-8' }));
    return res.end(body);
  }

  if (urlPath.startsWith('/.git') || urlPath.startsWith('/node_modules')) return notFound(res);

  const abs = safeJoin(ROOT, urlPath);
  return abs ? serveFile(req, res, abs) : notFound(res);
});

server.listen(PORT, () => {
  console.log(`\n  app/web  http://localhost:${PORT}/`);
  console.log(`  models   ${MODELS}`);
  console.log(`\n  第一次打开会下载约 1.6 GB 权重并缓存在浏览器里。Ctrl+C 停止。\n`);
});
