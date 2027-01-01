const fs = require("node:fs");
const path = require("node:path");
const app = path.join(process.env.LOCALAPPDATA,"Programs","CPM-o Desktop","resources","app","packages");
const admin = path.join(app,"admin-server","dist");
const gatewayFile = path.join(admin,fs.readdirSync(admin).find(n=>/^o\d+$/.test(n)),"gateway.js");
const { registerHooks } = require('node:module');
const { pathToFileURL } = require('node:url');
// Prefer the running backend, including any launch-time overrides.
const {execFileSync} = require("node:child_process");
const probe = [
    'for exe in /proc/[0-9]*/exe; do',
    '  [[ $(readlink "$exe") == */llama-omni-server ]] || continue',
    '  args=$(tr "\\0" " " < "${exe%/exe}/cmdline") || continue',
    '  if [[ " $args " == *" --port 19095 "* ]]; then echo "$args"; exit 0; fi',
    'done',
    'cat "$HOME/minicpm55/server.sh"'
].join("\n");
const launch = execFileSync("wsl.exe", ["-d","Ubuntu","--exec","bash","-c",probe],
                            {encoding:"utf8", windowsHide:true, timeout:15000});
const contextSize = Number(launch.match(/(?:^|\s)(?:-c|--ctx-size)\s+(\d+)\b/m)?.[1]);
if (!Number.isSafeInteger(contextSize) || contextSize < 1) throw new Error("Invalid backend context size");
const hook = registerHooks({
    load(url, context, next) {
        if (url !== pathToFileURL(gatewayFile).href) return next(url,context);
        const source = fs.readFileSync(gatewayFile,'utf8').replace(/(llm_context_limit:\s*)16384\b/,(_, key)=>key+contextSize);
        // Desktop turns off audio generation but omits the engine's TTS weight toggle.
        // Keep explicit use_tts overrides and audio-enabled clients intact.
        const initAnchor = "p.mode = 'full_duplex';";
        if (source.split(initAnchor).length !== 2) throw new Error('Unsupported Omni gateway init format');
        const normalized = source.replace(initAnchor, initAnchor +
            "\n    if (p.generate_audio === false && p.use_tts == null) p.use_tts = false;");
        return {format:'commonjs',shortCircuit:true,source:normalized};
    }
});
const engine = require(gatewayFile);
hook.deregister();
const reference = fs.readFileSync(path.join(__dirname,"reference.wav"),"base64");
async function start() {
    const gateway = await engine.gateway();
    gateway.ready(reference);
    console.log("Ready",new Date().toISOString(),process.pid,engine.enginePort,"context",contextSize);
    fs.writeFileSync(path.join(__dirname,"gateway.pid"),String(process.pid));
}
start().catch(e=>{console.error(e);process.exit(1)});
