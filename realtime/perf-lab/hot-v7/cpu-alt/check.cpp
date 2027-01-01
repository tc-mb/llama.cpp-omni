// CPU-only Q6_K AVX512-VNNI validation against legacy vector dot, based on hot-v7/cpu/bench.cpp.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <array>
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
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    std::vector<int32_t> experts(w->ne[2]);
    std::iota(experts.begin(),experts.end(),0);
    std::vector<int32_t> selected(k*n);
    for (int i=0; i<n; i++) {
        if (i%3==0) std::shuffle(experts.begin(),experts.end(),rnd);
        std::copy_n(experts.begin(),k,selected.begin()+i*k);
    }
    for (int mode : {0, 2}) { 
        std::vector<int32_t> ids=selected;
        int skipped=0;
        if (mode>=2) for (int i=0;i<k*n;i++) {
            if (mode==2 && ((i*7+i/8)%5<2)) {
                ids[i]=-1;
                skipped++;
            }
        }
        if (getenv("Q6_ROUTES")) {
            std::ifstream packed(getenv("Q6_ROUTES"),std::ios::binary);
            packed.seekg(mode?84*k*sizeof(int32_t):0);
            packed.read((char *)ids.data(),n*k*sizeof(int32_t));
            require(bool(packed),"read route");
            skipped=std::count(ids.begin(),ids.end(),-1);
        }
        ggml_set_name(id,mode?"v6_cold_ids":"regular");
        ggml_backend_tensor_set(id,ids.data(),0,ggml_nbytes(id));
        const int variants=2;
        std::vector<double> times[variants];
        const int reps=getenv("Q6_REPS")?std::atoi(getenv("Q6_REPS")):9;
        require(reps>=3,"invalid Q6_REPS");
        for (int r=-1; r<reps;++r) {
            for (int b=0;b<variants;++b) {
                const int j=(b+r+1)%variants;
                setenv("H7_Q6",std::to_string(j).c_str(),1);
                if(r<0)ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out));
                auto start=std::chrono::steady_clock::now();
                require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"compute failure");
                auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                if (r>=0) {times[j].push_back(us); continue;}
                ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
                if (j==0) ref=actual;
                require(!std::memcmp(ref.data(),actual.data(),actual.size()*sizeof(float)),"v6 parity failure");
            }
        }
        for(int j=0;j<variants;++j) {
            auto &v=times[j];
            std::sort(v.begin(),v.end());
            std::printf("%s,%s,%d,%d,%d,%d,%.3f,%.3f\n",w->name,ggml_type_name(w->type),n,mode,skipped,j,v[v.size()/2],v[(9*v.size()-1)/10]);
        }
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
    const int threads=getenv("Q6_THREADS")?std::atoi(getenv("Q6_THREADS")):1;
    require(threads>0&&threads<=16,"invalid Q6_THREADS");
    ggml_backend_cpu_set_n_threads(cpu,threads);
    std::set<std::string> needed={"blk.0.ffn_down_exps.weight"};
    std::puts("weight,type,tokens,mode,skipped,variant,median_us,p90_us");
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
        for (int n:{1,3,84}) check(cpu,w,n,true);
        ggml_backend_buffer_free(wb);ggml_free(wc);
    }
    require(needed.empty(),"missing weight");
    ggml_backend_free(cpu);gguf_free(meta);ggml_free(ctx);
    return 0;
} catch(const std::exception &e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
