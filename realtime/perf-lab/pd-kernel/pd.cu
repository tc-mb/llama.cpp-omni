// Single-device MiniCPM-o expert MLP latency and throughput probe.
// The two GGML backends share only immutable GGUF weights and one physical GPU.
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "gguf.h"
#include "common.cuh"
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>

namespace {
constexpr int K=8, H=2048, F=512;
void verify(bool ok, std::string why) {
    if (!ok) throw std::runtime_error(why);
}
void cu(cudaError_t rc, const char *call) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string(call)+" "+cudaGetErrorString(rc));
}
#define PD(x) cu((x),#x)
using Reset = int (*)();
Reset reset_paths = nullptr;

struct Lane {
    ggml_backend_t dev;
    cudaStream_t stream;
    explicit Lane(int priority) {
        dev = ggml_backend_cuda_init(0);
        verify(dev,"CUDA backend");
        auto *ctx=static_cast<ggml_backend_cuda_context *>(dev->context);
        verify(ctx->device==0 && !ctx->streams[0][0] && ctx->curr_stream_no==0,"CUDA ABI");
        PD(cudaStreamCreateWithPriority(&stream,cudaStreamNonBlocking,priority));
        // The context owns and destroys this private stream. We capture once
        // after warming up its own scratch allocator, without nested capture.
        ctx->streams[0][0]=stream;
        ctx->disable_graphs=true;
    }
    ~Lane() { ggml_backend_free(dev); }
};

struct Weights {
    ggml_context *ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor *gate,*up,*down;
    int experts;
    explicit Weights(Lane &lane, const char *model) {
        ggml_context *meta=nullptr;
        auto *gg=gguf_init_from_file(model,{true,&meta});
        verify(gg && meta,"GGUF metadata");
        ctx=ggml_init({1<<20,nullptr,true});
        auto tensor=[&](const char *name, int in, int out) {
            auto *t=ggml_get_tensor(meta,name);
            verify(t && t->type==GGML_TYPE_Q4_K && t->ne[0]==in && t->ne[1]==out,name);
            auto *w=ggml_dup_tensor(ctx,t);
            ggml_set_name(w,t->name);
            return w;
        };
        gate=tensor("blk.5.ffn_gate_exps.weight",H,F);
        up=tensor("blk.5.ffn_up_exps.weight",H,F);
        down=tensor("blk.5.ffn_down_exps.weight",F,H);
        experts=gate->ne[2];
        verify(experts==up->ne[2] && experts==down->ne[2] && experts>=128,"experts");
        buf=ggml_backend_alloc_ctx_tensors(ctx,lane.dev);
        verify(buf,"alloc weights");
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::ifstream file(model,std::ios::binary);
        for (auto *w : {gate,up,down}) {
            int64_t id=gguf_find_tensor(gg,w->name);
            size_t bytes=ggml_nbytes(w);
            verify(id>=0 && gguf_get_tensor_size(gg,id)==bytes,"weight size");
            file.seekg(gguf_get_data_offset(gg)+gguf_get_tensor_offset(gg,id));
            std::vector<char> host(bytes);
            file.read(host.data(),bytes);
            verify(bool(file),"read weights");
            ggml_backend_tensor_set(w,host.data(),0,bytes);
        }
        std::fprintf(stderr,"blk.5 Q4_K %d experts, %.2f MiB shared read-only weights\n",
                     experts,3*ggml_nbytes(gate)/1048576.0);
        gguf_free(gg); ggml_free(meta);
    }
    ~Weights() { ggml_backend_buffer_free(buf); ggml_free(ctx); }
};

struct Job {
    Lane &lane;
    ggml_context *ctx;
    ggml_backend_buffer_t buf;
    ggml_cgraph *graph;
    ggml_tensor *out;
    std::vector<float> ref;
    int n;

    Job(Lane &l, Weights &w, int tokens, int seed) : lane(l),n(tokens) {
        ctx=ggml_init({1<<20,nullptr,true});
        graph=ggml_new_graph_custom(ctx,64,false);
        auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,H,1,n);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,K,n);
        auto *probs=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,1,K,n);
        auto *gate=ggml_mul_mat_id(ctx,w.gate,x,ids);
        auto *up=ggml_mul_mat_id(ctx,w.up,x,ids);
        auto *act=ggml_swiglu_split(ctx,gate,up);
        auto *down=ggml_mul_mat_id(ctx,w.down,act,ids);
        auto *mix=ggml_mul(ctx,down,probs);
        ggml_build_forward_expand(graph,mix);
        ggml_tensor *v[K];
        for (int j=0; j<K; ++j) {
            v[j]=ggml_view_2d(ctx,mix,H,n,mix->nb[2],j*mix->nb[1]);
            ggml_build_forward_expand(graph,v[j]);
        }
        out=v[0];
        for (int j=1; j<K; ++j) {
            out=ggml_add(ctx,out,v[j]);
            ggml_build_forward_expand(graph,out);
        }
        buf=ggml_backend_alloc_ctx_tensors(ctx,lane.dev);
        verify(buf,"alloc graph");
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        std::vector<float> a(n*H),p(n*K);
        std::vector<int> route(n*K),pool(w.experts);
        std::iota(pool.begin(),pool.end(),0);
        for (auto &z : a) z=normal(rng);
        for (int t=0; t<n; ++t) {
            std::shuffle(pool.begin(),pool.end(),rng);
            std::copy_n(pool.begin(),K,route.begin()+t*K);
            float tot=0;
            for (int j=0;j<K;++j) tot+=(p[t*K+j]=std::exp(normal(rng)));
            for (int j=0;j<K;++j) p[t*K+j]/=tot;
        }
        ggml_backend_tensor_set(x,a.data(),0,ggml_nbytes(x));
        ggml_backend_tensor_set(ids,route.data(),0,ggml_nbytes(ids));
        ggml_backend_tensor_set(probs,p.data(),0,ggml_nbytes(probs));
        reset_paths();
        submit();
        PD(cudaStreamSynchronize(lane.stream));
        int mask=reset_paths();
        verify(mask==(n==1?44:4),"unexpected CUTLASS dispatch mask "+std::to_string(mask));
        ref.resize(H*n);
        ggml_backend_tensor_get(out,ref.data(),0,ggml_nbytes(out));
        for (float z : ref) verify(std::isfinite(z),"NaN or infinity in isolated reference");
    }

    void submit() {
        verify(ggml_backend_graph_compute_async(lane.dev,graph)==GGML_STATUS_SUCCESS,"submit");
    }
    void poison() { ggml_backend_tensor_memset(out,0xff,0,ggml_nbytes(out)); }
    size_t check() {
        std::vector<float> actual(ref.size());
        ggml_backend_tensor_get(out,actual.data(),0,ggml_nbytes(out));
        verify(!std::memcmp(ref.data(),actual.data(),ggml_nbytes(out)),"output differs from isolated reference");
        return actual.size();
    }
    ~Job() { ggml_backend_buffer_free(buf); ggml_free(ctx); }
};

struct Replay {
    cudaGraphExec_t exe=nullptr;
    cudaStream_t stream;
    std::vector<Job *> jobs;
    size_t nodes=0;
    explicit Replay(std::vector<Job *> j) : stream(j.front()->lane.stream),jobs(std::move(j)) {
        PD(cudaStreamBeginCapture(stream,cudaStreamCaptureModeRelaxed));
        for (auto *a : jobs) {
            verify(stream==a->lane.stream,"mixed streams within replay");
            a->submit();
        }
        cudaGraph_t g;
        PD(cudaStreamEndCapture(stream,&g));
        PD(cudaGraphGetNodes(g,nullptr,&nodes));
        verify(nodes>0,"empty capture");
        PD(cudaGraphInstantiate(&exe,g,nullptr,nullptr,0));
        PD(cudaGraphDestroy(g));
        launch();
        PD(cudaStreamSynchronize(stream));
    }
    void launch() { PD(cudaGraphLaunch(exe,stream)); }
    ~Replay() { cudaGraphExecDestroy(exe); }
};

struct Event {
    cudaEvent_t e;
    Event() { PD(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    void record(cudaStream_t s) { PD(cudaEventRecord(e,s)); }
    void wait(cudaStream_t s) { PD(cudaStreamWaitEvent(s,e,0)); }
    float us_from(Event &start) {
        float ms=0; PD(cudaEventElapsedTime(&ms,start.e,e)); return ms*1000.0f;
    }
};

struct Metrics {
    std::vector<float> p,d,first,total;
    size_t validated=0;
    void add(float pe,float de,float d0) {
        p.push_back(pe); d.push_back(de); first.push_back(d0); total.push_back(std::max(pe,de));
    }
};

float quantile(std::vector<float> v,float f=0.5f) {
    std::sort(v.begin(),v.end());
    return v.at(size_t(std::ceil(f*v.size()))-1);
}

struct Timeline {
    cudaStream_t clock;
    Event origin,pe,first,de;
    Timeline() { PD(cudaStreamCreateWithFlags(&clock,cudaStreamNonBlocking)); }
    ~Timeline() { cudaStreamDestroy(clock); }
    void run(int mode,Replay &p,Replay &d,Replay *tail,Metrics *m,bool validate) {
        std::vector<Job *> jobs;
        if (validate) {
            jobs=p.jobs;
            jobs.insert(jobs.end(),d.jobs.begin(),d.jobs.end());
            if (tail) jobs.insert(jobs.end(),tail->jobs.begin(),tail->jobs.end());
            for (auto *a : jobs) a->poison();
            PD(cudaDeviceSynchronize());
        }
        auto prefill=[&] { p.launch(); pe.record(p.stream); };
        auto decode=[&] {
            d.launch(); first.record(d.stream);
            if (tail) tail->launch();
            de.record(d.stream);
        };
        origin.record(clock);
        origin.wait(p.stream);
        origin.wait(d.stream);
        if (mode==1) {
            decode(); de.wait(p.stream); prefill();
        } else {
            prefill();
            if (mode==0) pe.wait(d.stream);
            decode();
        }
        pe.wait(clock); de.wait(clock);
        PD(cudaStreamSynchronize(clock));
        if (m && !validate) m->add(pe.us_from(origin),de.us_from(origin),first.us_from(origin));
        if (validate) for (auto *a : jobs) m->validated+=a->check();
    }
};

void bench(Replay &p, Replay &d, Replay &high, Replay *rest, Replay *hrest, int count, int reps) {
    const char *names[]={"p_then_d","d_then_p","overlap","overlap_high_d"};
    Metrics stats[4];
    Timeline timeline;
    for (int r=-5;r<reps;++r) {
        for (int i=0;i<4;++i) {
            int m=(r+8+i)%4;
            timeline.run(m,p,m==3?high:d,m==3?hrest:rest,r>=0 || r==-5 ? &stats[m] : nullptr,r==-5);
        }
    }
    for (int i=0;i<4;++i) {
        auto &s=stats[i];
        float t=quantile(s.total);
        std::printf("81,%d,%s,%d,%zu,%zu,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f\n",
                   count,names[i],reps,p.nodes,d.nodes+(rest?rest->nodes:0),s.validated,
                   quantile(s.p),quantile(s.first),quantile(s.first,.95f),quantile(s.d),t,
                   quantile(s.total,.95f),quantile(stats[0].total)/t,1000000.f/t);
    }
    std::fflush(stdout);
}
} // namespace

int main(int argc,char **argv) try {
    verify(argc==2 || argc==3,"pd model.gguf [repetitions]");
    int reps=argc==3 ? std::stoi(argv[2]):31;
    verify(reps>=5 && reps<=301,"repetitions range 5..301");
    reset_paths=reinterpret_cast<Reset>(dlsym(RTLD_DEFAULT,"cpm_test_reset"));
    verify(reset_paths,"expected perf-cutlass overlay");
    PD(cudaSetDevice(0));
    int low,high;
    PD(cudaDeviceGetStreamPriorityRange(&low,&high));
    cudaDeviceProp prop{};
    PD(cudaGetDeviceProperties(&prop,0));
    std::fprintf(stderr,"GPU %s, streams low=%d high=%d concurrentKernels=%d\n",prop.name,low,high,prop.concurrentKernels);
    Lane pl(low),dl(low),hl(high);
    Weights w(pl,argv[1]);
    Job prefill(pl,w,81,882),d0(dl,w,1,1099),h0(hl,w,1,1099);
    std::vector<std::unique_ptr<Job>> tail;
    std::vector<Job *> drest,hrest;
    for (int i=1;i<6;++i) {
        tail.emplace_back(std::make_unique<Job>(dl,w,1,1099+i)); drest.push_back(tail.back().get());
        tail.emplace_back(std::make_unique<Job>(hl,w,1,1099+i)); hrest.push_back(tail.back().get());
        verify(drest.back()->ref==hrest.back()->ref,"decode references diverged");
    }
    verify(d0.ref==h0.ref,"first decode references diverged");
    Replay p({&prefill}),d({&d0}),h({&h0}),dr(drest),hr(hrest);
    std::puts("p_tokens,d_steps,mode,reps,p_nodes,d_nodes,verified_f32,p_end_us,d_first_us,d_first_p95_us,d_end_us,total_us,total_p95_us,speed_vs_pd,pairs_per_s");
    bench(p,d,h,nullptr,nullptr,1,reps);
    bench(p,d,h,&dr,&hr,6,reps);
    return 0;
} catch (std::exception const &e) {
    std::fprintf(stderr,"pd failed: %s\n",e.what());
    return 1;
}
