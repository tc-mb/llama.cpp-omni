// Copy the llama.cpp-omni WebAssembly runtime out of node_modules into vendor/.
//
// app/web runs the same engine as the native app — llama.cpp-omni — compiled to
// WebAssembly by the wllama fork in omni/ (see omni/build.json for the exact
// engine and binding commits). These are not the stock @wllama/wllama npm
// binaries: stock wllama tracks upstream llama.cpp and lacks the WebGPU vision
// kernels (CONV_2D_DW, GROUP_NORM, …), bf16 matmul, f16 flash attention and
// device-memory accounting that MiniCPM-V needs on the GPU.
//
// The wasm builds are ~21 MB together, so they live in omni/*.tgz rather than
// in git as loose files: npm install unpacks them from the `file:` dependencies,
// and this script verifies their SHA-256 against omni/build.json before copying
// them into vendor/. A mismatch means the dependency was swapped for something
// else, so fail loudly rather than silently run a different engine.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const vendor = path.join(root, 'vendor');
const modules = path.join(root, 'node_modules');
const buildFile = path.join(root, 'omni', 'build.json');

const CORE = path.join(modules, '@wllama/wllama');
const COMPAT = path.join(modules, '@wllama/wllama-compat');

function fail(message) {
  console.error(`\n  ${message}\n`);
  process.exit(1);
}

function exists(p) {
  return fs.existsSync(p);
}

function sha256(file) {
  return crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
}

function copy(from, to) {
  fs.copyFileSync(from, to);
  return fs.statSync(to).size;
}

if (!exists(CORE)) fail('找不到 @wllama/wllama，请先在 app/web 目录下运行 npm install。');
if (!exists(buildFile)) {
  fail('找不到 omni/build.json：这个页面要求用 llama.cpp-omni 构建的 wllama，不能换成上游 npm 包。');
}

const build = JSON.parse(fs.readFileSync(buildFile, 'utf8'));
if (build.engine !== 'llama.cpp-omni' || !build.engineRef) {
  fail('omni/build.json 没有标明 llama.cpp-omni 引擎版本，无法确认运行时来源。');
}

fs.mkdirSync(vendor, { recursive: true });

const version = JSON.parse(fs.readFileSync(path.join(CORE, 'package.json'), 'utf8')).version;

const copies = [
  [path.join(CORE, 'esm/index.js'), path.join(vendor, 'wllama.js'), null],
  [path.join(CORE, 'esm/wasm/wllama.wasm'), path.join(vendor, 'wllama.wasm'), 'wllama.wasm'],
];

let compat = false;
if (exists(COMPAT)) {
  copies.push(
    [path.join(COMPAT, 'wasm/wllama.js'), path.join(vendor, 'compat.js'), null],
    [path.join(COMPAT, 'wasm/wllama.wasm'), path.join(vendor, 'compat.wasm'), 'compat.wasm'],
  );
  compat = true;
}

let bytes = 0;
for (const [from, to, hashKey] of copies) {
  if (!exists(from)) fail(`依赖里缺少 ${path.relative(root, from)}。`);
  if (hashKey) {
    const expected = build.sha256?.[hashKey];
    const actual = sha256(from);
    if (!expected) fail(`omni/build.json 缺少 ${hashKey} 的校验值。`);
    if (actual !== expected) {
      fail(
        `${path.relative(root, from)} 不是 omni/build.json 记录的 llama.cpp-omni 构建。\n` +
        `  期望 ${expected}\n  实际 ${actual}\n` +
        '请重新运行 npm install（依赖应指向 omni/ 下的 tarball），不要换成上游 @wllama/wllama。',
      );
    }
  }
  bytes += copy(from, to);
}

fs.writeFileSync(
  path.join(vendor, 'manifest.json'),
  JSON.stringify({
    version,
    compat,
    built: new Date().toISOString(),
    engine: build.engine,
    engineRepo: build.engineRepo,
    engineRef: build.engineRef,
    binding: build.binding,
    bindingRepo: build.bindingRepo,
    bindingRef: build.bindingRef,
    ciRun: build.ciRun,
    sourceBuilt: build.built,
    sha256: build.sha256,
  }, null, 2) + '\n',
);

const short = ref => String(ref || '').slice(0, 7);
console.log(
  `  vendor/: ${build.engine} @ ${short(build.engineRef)} · wllama ${version} @ ${short(build.bindingRef)}, ` +
  `${(bytes / 1e6).toFixed(1)} MB${compat ? '，含 compat 构建' : ''}`,
);
if (!compat) console.log('  提示：未安装 @wllama/wllama-compat，Safari / Firefox 的 WebGPU 不可用。');
