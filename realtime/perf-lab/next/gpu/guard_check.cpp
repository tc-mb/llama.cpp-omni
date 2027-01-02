// CPU-only dispatch tests. Real GGML metadata, mock device, never dereference data.
#include "ggml.h"
#include "ggml-backend-impl.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
struct ggml_backend_cuda_context {int device=0;};
struct Info {struct Dev {int cc=890;} devices[1];} info;
static const Info &ggml_cuda_info(){return info;}
static ggml_backend_buffer_type split_type{};
static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t t){return t==&split_type;}
#include "gdn5.cuh"
static int calls=0;
void gdn5::launch(ggml_backend_cuda_context &,ggml_tensor *){++calls;}

int main(int argc,char **argv){
    assert(argc==2);
    bool enabled=!strcmp(argv[1],"1");
    setenv("OMNI_GDN5",argv[1],1);
    ggml_backend_cuda_context ctx;
    ggml_backend_buffer buf{};
    auto *meta=ggml_init({4*1024*1024,nullptr,true});
    int checks=0;
    for(int t=1;t<=513;++t){
        auto *q=ggml_new_tensor_3d(meta,GGML_TYPE_F32,128,16,t);
        auto *k=ggml_new_tensor_3d(meta,GGML_TYPE_F32,128,16,t);
        auto *v=ggml_new_tensor_3d(meta,GGML_TYPE_F32,128,32,t);
        v->nb[2]=32768;v->nb[3]=t*v->nb[2];
        auto *g=ggml_new_tensor_3d(meta,GGML_TYPE_F32,1,32,t);
        auto *b=ggml_new_tensor_3d(meta,GGML_TYPE_F32,1,32,t);
        auto *s=ggml_new_tensor_1d(meta,GGML_TYPE_F32,524288);
        auto *out=ggml_gated_delta_net(meta,q,k,v,g,b,s);
        ggml_tensor *all[]={q,k,v,g,b,s,out};
        uintptr_t addr=0x10000000;
        for(auto *x:all){
            x->data=reinterpret_cast<void *>(addr);
            x->buffer=&buf;
            addr+=0x4000000;
        }
        auto probe=[&](bool allowed){
            int n=calls;
            bool hit=gdn5::try_gdn(ctx,out);
            assert(hit==(enabled&&allowed) && calls==n+int(hit));
            ++checks;
        };
        probe(t>=8&&t<=512);
        if(t!=81)continue;
        for(auto *x:all){
            auto orig=*x;
            x->nb[0]=2;probe(false);*x=orig;
            x->type=GGML_TYPE_F16;probe(false);*x=orig;
            x->ne[0]--;probe(false);*x=orig;
            x->data=nullptr;probe(false);*x=orig;
            x->buffer=nullptr;probe(false);*x=orig;
            if(x!=out){
                auto *dst=out->data;
                out->data=x->data;probe(false);
                out->data=(void *)(uintptr_t(x->data)+ggml_nbytes(x)-16);probe(false);
                out->data=(void *)(uintptr_t(x->data)-ggml_nbytes(out)+16);probe(false);
                out->data=(void *)(uintptr_t(x->data)+ggml_nbytes(x));probe(true);
                out->data=dst;
            }
            if(x!=s){
                x->nb[1]+=4;probe(false);*x=orig;
            }
            if(x!=out&&x!=s){
                x->nb[2]+=4;probe(false);*x=orig;
            }
        }
        info.devices[0].cc=860;probe(false);info.devices[0].cc=890;
        buf.buft=&split_type;probe(false);buf.buft=nullptr;
        q->nb[2]=k->nb[2]=32768;probe(true);
        v->nb[2]=16384;probe(true);
        v->data=(void *)(uintptr_t(v->data)+4);probe(false);
    }
    ggml_free(meta);
    printf("OMNI_GDN5=%s checks=%d dispatches=%d\n",argv[1],checks,calls);
}
