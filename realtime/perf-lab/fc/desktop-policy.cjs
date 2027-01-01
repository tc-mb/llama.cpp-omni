// Offline fixture: use shipped defaults and the real foreground composition path.
// No live client, user config, cookies, tools, memory, database, audio or network.
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve(process.argv[2]);
process.chdir(root);
const plugins = path.join(root,'packages/core/dist/plugins');
const { InteractionBridgeCenter, interactionConfigSpec } = require(path.join(plugins,'interaction-bridge'));
const { O5Adapter, o5ConfigSpec } = require(path.join(plugins,'o5-adapter'));
const { SemanticV5Codec } = require(path.join(plugins,'o5-adapter/wire-dialect'));
const {version} = require(path.join(root,'app-version.json'));
const make = (cls, fields) => Object.create(cls.prototype, Object.getOwnPropertyDescriptors(fields));
const ctx = {configCenter:{get:(_namespace, _key, fallback) => fallback}};
ctx.o5 = make(O5Adapter, {
    ctx,
    config: {...o5ConfigSpec.defaults, mediaMode:'video', generateAudio:false},
    sessionFcEnabled:true, sessionMediaMode:'video', transportDialect:'semantic-v5',
    get capabilities() { return this.configuredCapabilities; },
});
const bridge = make(InteractionBridgeCenter, {
    ctx, config:interactionConfigSpec.defaults, warnedMissingFrontendTools:new Set(),
});
const placeholder = {
    sessionId:'00000000-0000-4000-8000-000000000001', locale:'zh-CN',
    sessionStartedAt:'2026-12-31T00:00:00.000Z', timezone:'Asia/Shanghai', utcOffsetMinutes:480,
};
const composed = bridge.composeForegroundPrompt(placeholder);
const taskPrompt = composed.finalTaskPrompt.replaceAll(composed.runtime.currentTimeIso, placeholder.sessionStartedAt);
const init = ctx.o5.buildInit({taskPrompt, tools:composed.toolDefinitions,
    forcedToolNames:composed.forcedTools, generateAudio:false});
const {payload} = new SemanticV5Codec().encode(init);
assert.equal(payload.fc_duplex,true);
assert.equal(payload.input_mode,'omni');
assert.equal(payload.generate_audio,false);
assert.equal(payload.config.decoding_policy,'constrained_decoding');
assert(payload.system.segments.every(s => s.kind==='text'));
assert(payload.system.tools.length > 1);
console.error({version, textChars:taskPrompt.length, tools:payload.system.tools.map(t=>t.function.name), config:payload.config});
process.stdout.write(JSON.stringify(payload,null,2)+'\n');
