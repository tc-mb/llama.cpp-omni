// Copy the wllama runtime out of node_modules into vendor/.
//
// The wasm builds are ~28 MB together and change with the dependency, so they are
// not in the repository. `npm install` runs this automatically; `npm run setup`
// re-runs it after a version bump. The manifest tells the page whether the compat
// build (Safari/Firefox WebGPU) is present, so a partial setup still works.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const vendor = path.join(root, 'vendor');
const modules = path.join(root, 'node_modules');

const CORE = path.join(modules, '@wllama/wllama');
const COMPAT = path.join(modules, '@wllama/wllama-compat');

function fail(message) {
  console.error(`\n  ${message}\n`);
  process.exit(1);
}

function copy(from, to) {
  fs.copyFileSync(from, to);
  return fs.statSync(to).size;
}

function exists(p) {
  return fs.existsSync(p);
}

if (!exists(CORE)) fail('找不到 @wllama/wllama，请先在 app/web 目录下运行 npm install。');

fs.mkdirSync(vendor, { recursive: true });

const version = JSON.parse(fs.readFileSync(path.join(CORE, 'package.json'), 'utf8')).version;

const copies = [
  [path.join(CORE, 'esm/index.js'), path.join(vendor, 'wllama.js')],
  [path.join(CORE, 'esm/wasm/wllama.wasm'), path.join(vendor, 'wllama.wasm')],
];

let compat = false;
if (exists(COMPAT)) {
  copies.push(
    [path.join(COMPAT, 'wasm/wllama.js'), path.join(vendor, 'compat.js')],
    [path.join(COMPAT, 'wasm/wllama.wasm'), path.join(vendor, 'compat.wasm')],
  );
  compat = true;
}

let bytes = 0;
for (const [from, to] of copies) {
  if (!exists(from)) fail(`依赖里缺少 ${path.relative(root, from)}。`);
  bytes += copy(from, to);
}

fs.writeFileSync(
  path.join(vendor, 'manifest.json'),
  JSON.stringify({ version, compat, built: new Date().toISOString() }, null, 2) + '\n',
);

console.log(`  vendor/: wllama ${version}, ${(bytes / 1e6).toFixed(1)} MB${compat ? '，含 compat 构建' : ''}`);
if (!compat) console.log('  提示：未安装 @wllama/wllama-compat，Safari / Firefox 的 WebGPU 不可用。');
