// The filter shares the original split/copy checks in minicpm_transfer.
// This records addresses only, no I/O or device work while checking the plan.
struct h9_io {
    void *up=nullptr,*device=nullptr,*from[3]={},*to[3]={};
    bool prepare(ggml_backend_sched_split *s, ggml_tensor **copies, size_t bytes, bool read) {
        if(read ? (s->n_inputs!=3 || bytes!=8256) : (s->n_inputs!=1 || bytes!=8192)) return false;
        for(int j=0;j<s->n_inputs;++j){
            auto t=s->inputs[j], c=copies[j];
            if(!ggml_is_contiguous(t) || !ggml_is_contiguous(c) ||
               strcmp(ggml_backend_buft_name(minicpm_buffer(read?c:t)->buft),"CUDA_Host")) return false;
            size_t n=ggml_nbytes(t);
            if(!read){
                if(t->type!=GGML_TYPE_F32)return false;
                up=t->data;device=c->data;
            }else{
                int i=(n==8192 && t->type==GGML_TYPE_F32)?0:n==32?(t->type==GGML_TYPE_I32?1:2):-1;
                if(i<0 || from[i])return false;
                from[i]=t->data;to[i]=c->data;
            }
        }
        return true;
    }
    bool enqueue(ggml_backend_t gpu,int mapped){
        using plan_fn=int(*)(ggml_backend_t,void*,void*,void**,void**,int);
        static auto plan=[]()->plan_fn {
            void *lib=dlopen("libggml-cuda.so.0",RTLD_NOW|RTLD_NOLOAD);
            return lib?reinterpret_cast<plan_fn>(dlsym(lib,"h9_plan")):nullptr;
        }();
        return plan && plan(gpu,up,device,from,to,mapped);
    }
};
