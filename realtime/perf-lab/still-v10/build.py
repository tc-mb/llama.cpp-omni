"""Build libomni for the existing full v7 model, changing only the encoder."""
from pathlib import Path
import os,subprocess,shlex,difflib
root=Path.home()/'minicpm55'
out=root/'perf-still-v10'
out.mkdir(exist_ok=True)
here=Path(__file__).resolve().parent
base=root/'perf-hot-v6'
original=code=(base/'omni.cpp').read_text()
def edit(key,val):
    global code
    if code.count(key)!=1:raise RuntimeError(key)
    code=code.replace(key,val)
mark='static void duplex_encoder_thread_func(omni_context * ctx_omni, common_params * params) {'
edit(mark,(here/'still.inc').read_text()+'\n'+mark+'\n    StillVideo still;')
edit('        auto vpm_task = [&]() -> double {',r'''        still.action="bypass";
        const bool compare = still.mode!=StillVideo::Off && has_img && has_aud &&
            ctx_omni->version==omni::OmniVersion::O5 && ctx_omni->fc_mode &&
            !ctx_omni->use_tts && !ctx_omni->strategy_hd && req->hd_seq<0 && effective_slices==1;
        if(!compare)still.clear();
        auto vpm_task = [&]() -> double {''')
mark='            if (!omni_image_embed_make_chunks_ex(\n                    ctx_omni->ctx_vision,'
edit(mark,'''            std::vector<uint8_t> frame;
            const bool valid=compare && StillVideo::read(*req,frame);
            if(valid){
                if(still.hit(*req,effective_slices,frame,*packet)){
                    return std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-t0).count();
                }
                still.action="new";
            }else still.clear();
'''+mark)
edit('&packet->vision_grid, req->image_bytes.get(), req->decoded_image.get())',
     '&packet->vision_grid, valid?&frame:req->image_bytes.get(), req->decoded_image.get())')
mark='                vision_failed = true;\n            }\n            auto t1'
edit(mark,'''                vision_failed = true;
                still.clear();
            }else if(valid)still.save(*req,effective_slices,frame,*packet);
            auto t1''')
# apm_task alone writes this flag. Consume only after its future has joined.
mark='        auto apm_task = [&]() -> double {'
edit(mark,'        bool silent=false;\n'+mark)
mark='                if (req->pcm && !req->pcm->empty()) {'
edit(mark,mark+'\n                    if(still.mode==StillVideo::Guard)silent=StillVideo::quiet(*req->pcm);')
mark='                           audition_decode_audio(bytes.data(), bytes.size(), pcm)) {'
edit(mark,mark+'\n                    if(still.mode==StillVideo::Guard)silent=StillVideo::quiet(pcm);')
mark='        auto t_enc_end = std::chrono::high_resolution_clock::now();'
edit(mark,r'''        if (packet->failed || packet->audio_embed.empty())still.clear();
        else still.after_audio(silent,*packet);
        if(still.trace)fprintf(stderr,"[still] index=%d mode=%d action=%s vision=%zu audio=%zu slices=%d ok=%d\n",
            req->index,(int)still.mode,still.action,
            packet->vision_embed.empty()?size_t(0):packet->vision_embed[0].size()/hidden_size,
            packet->audio_embed.size()/hidden_size,effective_slices,int(!packet->failed));
'''+mark)
code='#include <fstream>\n'+code
(out/'still.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),code.splitlines(True))))

(out/'omni.cpp').write_text(code)
build=root/'build/tools/omni'
obj=build/'CMakeFiles/omni.dir'
flags={k:shlex.split(v) for line in (obj/"flags.make").read_text().splitlines() for k,sep,v in [line.partition(" = ")] if sep}
link=shlex.split((obj/'link.txt').read_text())
link[link.index('-o')+1]=str(out/'libomni.new.so')
link[link.index('CMakeFiles/omni.dir/omni.cpp.o')]=str(out/'omni.o')
subprocess.run([link[0],*flags['CXX_DEFINES'],*flags['CXX_INCLUDES'],*flags['CXX_FLAGS'],'-o',str(out/'omni.o'),'-c',str(out/'omni.cpp')],cwd=out,check=True)
link.extend(['-L'+str(root/'perf-hot-v7'),'-lhot_v6','-Wl,-rpath,'+str(root/'perf-hot-v7')])
subprocess.run(link,cwd=build,check=True)
os.replace(out/'libomni.new.so',out/'libomni.so')
print('built',out)
