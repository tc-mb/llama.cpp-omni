#include <dlfcn.h>
#include <cstdlib>
#include "api.h"
extern "C" int h9_pull(void *, const void *,const void *,const void *,void *,void *,void *);

static int h9_mode() {
    static const char * path = getenv("H9_SWITCH");
    static int mode = getenv("H9_MODE") ? atoi(getenv("H9_MODE")) : 0;
    if (!path) return mode;
    // Only for within-process crossover runs. Write atomically between sessions.
    FILE * f = fopen(path, "r");
    if (!f) return 0;
    int val = fgetc(f);
    fclose(f);
    return val >= '0' && val <= '7' ? val-'0' : 0;
}

static bool h9_trace() {
    static const bool on = minicpm_enabled("H9_TRACE");
    return on;
}
static void h9_dump(ggml_backend_sched_t sched, int idx, ggml_tensor ** copies) {
    auto s = sched->splits + idx;
    static thread_local int once = 0;
    if (once++ || idx+1>=sched->n_splits) return;
    auto next=s+1;
    auto copy=tensor_copy(s->graph.nodes[s->graph.n_nodes-1],next->backend_id,sched->cur_copy);
    fprintf(stderr,"[h9] split %d,n=%d next=%d inputs=%d out=%p\n",idx,s->graph.n_nodes,next->graph.n_nodes,next->n_inputs,copy ? copy->data : nullptr);
    for(int j=0;j<s->n_inputs;j++) {
        auto t=s->inputs[j];
        fprintf(stderr,"[h9] D2H %s %s %s %zu %d %p -> %p\n",t->name,ggml_type_name(t->type),ggml_backend_buffer_name(minicpm_buffer(copies[j])),ggml_nbytes(t),(int)ggml_is_contiguous(t),t->data,copies[j]->data);
    }
    for(int k : {-1,1}) {
        auto &g=s[k].graph;
        for(int i=k<0?std::max(0,g.n_nodes-10):0;i<(k<0?g.n_nodes:std::min(12,g.n_nodes));++i) {
            auto t=g.nodes[i];
            fprintf(stderr,"[h9] %d %s %s %p %zu ",i,ggml_op_desc(t),t->name,t->data,ggml_nbytes(t));
            for(auto a:t->src) if (a) fprintf(stderr," <- %s(%p)",a->name,a->data);
            fprintf(stderr,"\n");
        }
    }
}
static bool h9_mapped(ggml_backend_t gpu, ggml_backend_sched_split *s, ggml_tensor **copies) {
    using stream_type = void *(*)(ggml_backend_t);
    static auto get_stream = []() -> stream_type {
        void *lib = dlopen("libggml-cuda.so.0",RTLD_NOW|RTLD_NOLOAD);
        if (!lib) return nullptr;
        return reinterpret_cast<stream_type>(dlsym(lib,"h9_stream"));
    }();
    if (!get_stream) return false;
    int ids[3]={-1,-1,-1};
    for (int i=0;i<3;i++){
        auto t=s->inputs[i];
        if(!ggml_is_contiguous(t) || !ggml_is_contiguous(copies[i])) return false;
        size_t n=ggml_nbytes(t);
        if(n==8192 && t->type==GGML_TYPE_F32) ids[0]=i;
        else if(n==32) ids[t->type==GGML_TYPE_I32?1:2]=i;
    }
    int a=ids[0],b=ids[1],c=ids[2];
    if (a<0 || b<0 || c<0) return false;
    return h9_pull(get_stream(gpu),s->inputs[a]->data,s->inputs[b]->data,s->inputs[c]->data,
            copies[a]->data,copies[b]->data,copies[c]->data)!=0;
}
