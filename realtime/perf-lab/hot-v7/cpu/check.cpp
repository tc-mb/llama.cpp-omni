// CPU-only validation of the v6 masked expert operator against the ordinary path.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" int hot_v6_cpu_ready(void);
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void check(ggml_backend_t cpu, ggml_tensor *w, int n, bool vnni) {
    auto *ctx = ggml_init({1u<<20, nullptr, true});
    const int k=8, rows=w->ne[0]==2048 ? 1 : 8;
    auto *x = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,w->ne[0],rows,n);
    auto *id = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,k,n);
    auto *out = ggml_mul_mat_id(ctx,w,x,id);
    auto *graph = ggml_new_graph_custom(ctx,32,false);
    ggml_build_forward_expand(graph,out);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,cpu);
    require(buf,"allocation failure");
    setenv("GGML_CPU_MINICPM_VNNI", vnni ? "1" : "0", 1);
    std::mt19937 rnd(88621+n);
    std::normal_distribution<float> norm;
    std::vector<float> input(ggml_nelements(x)), ref(ggml_nelements(out)), actual(ref.size());
    for (auto &v:input) v=norm(rnd);
    if(getenv("H7_CROSS")) {
        // Mix all-zero rows, zero blocks and ordinary activations.
        for (size_t i=0;i<input.size();i+=256) {
            if((i/w->ne[0])%11==0 || (i/256)%7==0)std::fill_n(input.begin()+i,256,0.f);
        }
    }
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    std::vector<int32_t> experts(w->ne[2]);
    std::iota(experts.begin(),experts.end(),0);
    std::vector<int32_t> selected(k*n);
    for (int i=0; i<n; i++) {
        if (i%3==0) std::shuffle(experts.begin(),experts.end(),rnd);
        std::copy_n(experts.begin(),k,selected.begin()+i*k);
    }
    for (int mode=0;mode<=4;mode++) {
        if(getenv("H7_CROSS")) {
            setenv("OMNI_V7_CPU",mode?"13":"0",1);
            setenv("H7_Q6",mode?"1":"0",1);
        }
        std::vector<int32_t> ids=selected;
        int skipped=0;
        if (mode>=2) for (int i=0;i<k*n;i++) {
            if (mode==3 || (mode==2 && ((i*7+i/8)%5<3)) || (mode==4 && i%8!=1)) {
                ids[i]=-1;
                skipped++;
            }
        }
        ggml_set_name(id,mode?"v6_cold_ids":"regular");
        ggml_backend_tensor_set(id,ids.data(),0,ggml_nbytes(id));
        ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out));
        require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"compute failure");
        ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
        if (!mode) ref=actual;
        double max_abs=0.;
        int different=0;
        for (size_t i=0;i<actual.size();++i) {
            float expected=ids[i/out->ne[0]]==-1 ? 0.f : ref[i];
            require(std::isfinite(actual[i]),"nonfinite result");
            different+=std::memcmp(&expected,&actual[i],sizeof(float))!=0;
            max_abs=std::max(max_abs,std::abs(double(actual[i])-expected));
        }
        std::printf("%s,%s,%d,%d,%d,%d,%zu,%d,%.9g\n",w->name,ggml_type_name(w->type),n,vnni,mode,skipped,actual.size(),different,max_abs);
        require(different==0,"unexpected masked or cold values");
    }
    ggml_backend_buffer_free(buf); ggml_free(ctx);
}
int main(int argc,char **argv) try {
    require(hot_v6_cpu_ready()==6 && argc==2,"usage: check path-to-full-gguf");
    ggml_context *ctx=nullptr;
    auto *meta=gguf_init_from_file(argv[1],{true,&ctx});
    require(meta&&ctx,"GGUF metadata unavailable");
    std::ifstream f(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();
    require(cpu,"CPU backend unavailable");
    ggml_backend_cpu_set_n_threads(cpu,10);
    std::set<std::string> needed={"blk.0.ffn_gate_exps.weight","blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight","blk.5.ffn_down_exps.weight"};
    std::puts("weight,type,tokens,vnni,mode,skipped,values,different,max_abs");
    for (int i=0;i<gguf_get_n_tensors(meta);i++) {
        std::string name=gguf_get_tensor_name(meta,i);
        if (!needed.erase(name)) continue;
        auto *wc=ggml_init({1u<<20,nullptr,true});
        auto *w=ggml_dup_tensor(wc,ggml_get_tensor(ctx,name.c_str()));
        ggml_set_name(w,name.c_str());
        auto wb=ggml_backend_alloc_ctx_tensors(wc,cpu);
        require(wb,"weight allocation failure");
        ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        f.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,i));
        f.read((char *)w->data,ggml_nbytes(w));
        require(bool(f),"weight read failed");
        for (int n:{1,3,84}) for(bool vnni:{false,true}) check(cpu,w,n,vnni);
        ggml_backend_buffer_free(wb);ggml_free(wc);
    }
    require(needed.empty(),"missing weight");
    ggml_backend_free(cpu);gguf_free(meta);ggml_free(ctx);
    return 0;
} catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
