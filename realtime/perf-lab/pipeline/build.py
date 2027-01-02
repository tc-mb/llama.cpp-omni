#!/usr/bin/env python3
"""Build an isolated, opt-in one-slot AV pre-encoder from the HTTP variant."""
import os
import shlex
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
base = Path.home() / "minicpm55"
out = base / "perf-pipeline"
build = base / "build/tools/server"
src = base / "partial"
out.mkdir(exist_ok=True)
vendor = out / "cpp-httplib"
vendor.mkdir(exist_ok=True)
ws = (base / "perf-fc/http/ws_handler.cpp").read_text()
http = (src / "vendor/cpp-httplib/httplib.h").read_text()

def change(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError("Changed source anchor: " + before)
    return text.replace(before, after)

# A close from a failure or shutdown must unblock the outstanding WS reader.
# A second read for the close handshake would race the sole frame reader.
http = change(http, "  ~WebSocket();",
              """  ~WebSocket();
  void close_pipeline(CloseStatus status, const std::string &reason);""")
start = http.index("inline void WebSocket::close(CloseStatus")
end = http.index("  // RFC 6455 Section 7.1.1:", start)
cancel = http[start:end].replace("WebSocket::close(", "WebSocket::close_pipeline(")
cancel += "  ::shutdown(strm_.socket(), SHUT_RD);\n}\n\n"
http = http[:start] + cancel + http[start:]
(vendor / "httplib.h").write_text(http)
(vendor / "httplib_stub.cpp").write_text((src/"vendor/cpp-httplib/httplib_stub.cpp").read_text())

def edit(before, after):
    global ws
    ws = change(ws, before, after)

edit('#include "release_omp.h"', '#include "release_omp.h"\n#include <future>')
edit("struct WsSendState {", "struct WsSendState {\n    std::atomic<bool> pipeline{false};")
if ws.count("ws->close(status, reason);") != 2:
    raise RuntimeError("unexpected WS close path")
ws = ws.replace("ws->close(status, reason);", "if (pipeline.load()) ws->close_pipeline(status, reason); else ws->close(status, reason);")
edit("// Connection registration scope guard:", '#include "reader.inc"\n\n// Connection registration scope guard:')
edit("    auto fail_fast = [&]", "    std::future<AvPending> next_av;\n    auto fail_fast = [&]")
edit("        release_session(session_id);\n        for (const auto & path : retained_media_files)", """        if (next_av.valid()) {
            send_state->close();
            next_av.get().retain(retained_media_files);
        }
        release_session(session_id);
        for (const auto & path : retained_media_files)""")
edit("    while (true) {\n        read_result = ws.read(raw);", """    const char * pipeline_env = std::getenv("OMNI_AV_PIPELINE");
    const bool av_enabled = pipeline_env && std::strcmp(pipeline_env, "1") == 0 &&
        is_o5 && parsed_init.fc_duplex && parsed_init.input_mode == "omni" &&
        !parsed_init.use_tts && !parsed_init.generate_audio && octx->duplex_mode &&
        octx->async && octx->system_prompt_initialized && octx->duplex &&
        octx->ctx_vision && octx->ctx_audio && !octx->strategy_hd;
    send_state->pipeline.store(av_enabled);
    auto previous_decode_end = AvPending::clock::now();
    if (av_enabled) LOG_INF("[av-pipe] enabled one-frame AV lookahead\\n");
    while (true) {
        AvPending av;
        if (next_av.valid()) {
            av = next_av.get();
            av.retain(retained_media_files);
            raw = std::move(av.raw);
            read_result = av.result;
            if (av.failed) {
                fail_fast(session_id, "prefill_failed");
                return;
            }
        } else {
            read_result = ws.read(raw);
        }""")
edit("        const auto t_request_start = std::chrono::steady_clock::now();\n        response_seq++;",
     """        const auto t_request_start = av.queued ? av.received : std::chrono::steady_clock::now();
        response_seq++;""")
edit("            std::string audio_path = TempMediaFiles::write_audio_wav(\n                parsed_input.audio_b64, temp_dir, input_index);",
     """            std::string audio_path = av.queued ? av.audio : TempMediaFiles::write_audio_wav(
                parsed_input.audio_b64, temp_dir, input_index);""")
edit("                image_path = TempMediaFiles::write_image_jpeg(\n                    parsed_input.video_frames_b64[0], temp_dir, input_index);",
     """                image_path = av.queued ? av.image : TempMediaFiles::write_image_jpeg(
                    parsed_input.video_frames_b64[0], temp_dir, input_index);""")
edit("            retained_media_files.push_back(audio_path);\n            if (!image_path.empty()) {",
     """            if (!av.queued) retained_media_files.push_back(audio_path);
            if (!av.queued && !image_path.empty()) {""")
edit("            const double queue_wait_ms = elapsed_ms(t_request_start, t_prefill_start);\n            {\n                std::lock_guard<std::mutex> lock(octx_mutex);\n                int max_slice = parsed_input.max_slice_nums;",
     """            const double queue_wait_ms = elapsed_ms(t_request_start, t_prefill_start);
            if (!av.queued) {
                std::lock_guard<std::mutex> lock(octx_mutex);
                int max_slice = parsed_input.max_slice_nums;""")
edit("""            const double prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
            stamp_progress(); // prefill finished
            const int fc_unit_index = octx->fc_unit_index;""",
     """            const double prefill_ms = av.queued ? av.submit_ms : elapsed_ms(t_prefill_start, t_prefill_end);
            stamp_progress();
            const double lead = av.queued ? std::max(0.0, elapsed_ms(av.submitted, previous_decode_end)) : 0.0;
            if (av_enabled) {
                if (std::getenv("OMNI_AV_TRACE"))
                    LOG_INF("[av-pipe] frame=%d queued=%d lead_ms=%.2f\\n", input_index, int(av.queued), lead);
                try {
                    next_av = std::async(std::launch::async, av_read_one, std::ref(ws), octx,
                                         std::ref(octx_mutex), temp_dir, input_index+1, session_max_slice);
                } catch (const std::system_error &) {
                    LOG_WRN("[av-pipe] reader unavailable, using serial input\\n");
                }
            }""")
edit("            stamp_progress(); // frame-level fallback heartbeat\n            const double generate_ms",
     """            previous_decode_end = AvPending::clock::now();
            const int fc_unit_index = octx->fc_unit_index;
            stamp_progress(); // frame-level fallback heartbeat
            const double generate_ms""")
edit('                m["prefill_submit_ms"] = prefill_ms;',
     '''                m["prefill_submit_ms"] = prefill_ms;
                if (av_enabled) m["av_submit_lead_ms"] = lead;''')
(out/"ws_handler.cpp").write_text(ws)

def compile_one(options):
    folder, input_file, target = options
    flags = {}
    for line in (folder/"flags.make").read_text().splitlines():
        key, sep, value = line.partition(" = ")
        if sep:
            flags[key] = shlex.split(value)
    subprocess.run(["/usr/bin/c++", *flags["CXX_DEFINES"], "-I",str(out), "-I",str(vendor),
                    "-I",str(here), "-I",str(here.parent/"fc"), *flags["CXX_INCLUDES"],
                    *flags["CXX_FLAGS"], "-o",target,"-c",str(input_file)],cwd=out,check=True)

obj = build/"CMakeFiles/llama-omni-server.dir"
stub = base/"build/vendor/cpp-httplib/CMakeFiles/cpp-httplib.dir"
units = [(obj, out/"ws_handler.cpp", "ws.o"), (obj, src/"tools/server/server-omni.cpp","server.o"),
         (stub, vendor/"httplib_stub.cpp","http.o")]
with ThreadPoolExecutor(3) as pool:
    list(pool.map(compile_one,units))
link = shlex.split((obj/"link.txt").read_text())
for original,new in [("CMakeFiles/llama-omni-server.dir/ws_handler.cpp.o","ws.o"),
                     ("CMakeFiles/llama-omni-server.dir/server-omni.cpp.o","server.o"),
                     ("../../vendor/cpp-httplib/libcpp-httplib.a","http.o"),
                     ("../../bin/llama-omni-server","server.new")]:
    assert link.count(original)==1
    link[link.index(original)] = str(out/new)
assert link[link.index("-o")+1] == str(out/"server.new")
subprocess.run([*link, "-lgomp"],cwd=build,check=True)
os.replace(out/"server.new",out/"llama-omni-server")
print(out/"llama-omni-server")
