// Launch the locally installed gateway only on 127.0.0.1:8067 for the experiment.
// No edits to the installed app, gateway process, or production PID file.
const fs = require("node:fs"), path = require("node:path");
const {registerHooks}=require("node:module"), {pathToFileURL}=require("node:url");
const admin=path.join(process.env.LOCALAPPDATA,"Programs","CPM-o Desktop","resources","app","packages","admin-server","dist");
const f=path.join(admin,fs.readdirSync(admin).find(n=>/^o\d+$/.test(n)),"gateway.js");
const hook=registerHooks({load(url,ctx,next){
  if(url!==pathToFileURL(f).href)return next(url,ctx);
  let source=fs.readFileSync(f,"utf8");
  function change(k,v){
    if(source.split(k).length!==2)throw Error("gateway source changed: "+k);
    source=source.replace(k,v);
  }
  change("exports.enginePort = 19095;","exports.enginePort = 19096;");
  change("const port = Number(endpoint.port);","const port = 8067;");
  change("p.mode = 'full_duplex';","p.mode = 'full_duplex';\n    if (p.generate_audio === false && p.use_tts == null) p.use_tts = false;");
  source=source.replace(/(llm_context_limit:\s*)16384\b/,(_,key)=>key+"32768");
  if(!/llm_context_limit:\s*32768\b/.test(source))throw Error("context mismatch");
  return {format:"commonjs",shortCircuit:true,source};
}});
const engine=require(f);hook.deregister();
if(engine.host!=="127.0.0.1"||engine.enginePort!==19096)throw Error("not trial");
engine.gateway().then(g=>{
  g.ready(fs.readFileSync(path.join(__dirname,"../../runtime/reference.wav"),"base64"));
  console.log("RT12 ready",process.pid);
}).catch(e=>{console.error(e);process.exit(1)});
process.stdin.resume();
process.stdin.on("end",()=>process.exit(0));
