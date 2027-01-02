// Private scheduler overlay; dispatch only a recognized four-node expert MLP.
#include "api.h"
#include <atomic>
#include <mutex>
#include <dlfcn.h>
static bool hot_cpu_compatible(){
    void *h=dlopen("libggml-cpu.so.0",RTLD_NOW|RTLD_NOLOAD);
    if(!h)return false;
    auto ready=reinterpret_cast<int(*)()>(dlsym(h,"hot_v6_cpu_ready"));
    const bool ok=ready && ready()==6;
    dlclose(h);return ok;
}
struct H6Local {
    H6Job map;
    ggml_tensor ids,op[4];
    ggml_tensor *nodes[5];
    std::once_flag flag;
    void wait(){std::call_once(flag,[]{hot_v6_finish();});}
};
static bool h6_submit(ggml_cgraph &g,H6Local &j){
    static const bool ready=hot_cpu_compatible();
    static bool printed=false;
    const auto glu=g.nodes[2],down=g.nodes[3];
    const auto gate=glu->src[0],up=glu->src[1];
    const auto ids=g.nodes[0]->src[2],x=g.nodes[0]->src[1];
    int l=-1;
    if(!printed){
        printed=true;
        fprintf(stderr,"[hot6] cpu_abi=%d graph=%d glu=%s weights=%s,%s,%s buffer=%s x=%lld/%lld/%lld ids=%lld/%lld\n",int(ready),g.n_nodes,
            ggml_op_desc(glu),g.nodes[0]->src[0]->name,g.nodes[1]->src[0]->name,down->src[0]->name,
            ggml_backend_buffer_name(minicpm_buffer(g.nodes[0]->src[0])),
            (long long)x->ne[0],(long long)x->ne[1],(long long)x->ne[2],(long long)ids->ne[0],(long long)ids->ne[1]);
    }
    if(!ready||glu->op!=GGML_OP_GLU||ggml_get_glu_op(glu)!=GGML_GLU_OP_SWIGLU||
        !((gate==g.nodes[0]&&up==g.nodes[1])||(gate==g.nodes[1]&&up==g.nodes[0]))||
        down->src[1]!=glu||down->src[2]!=ids||g.nodes[1]->src[2]!=ids||g.nodes[1]->src[1]!=x||
        !ids||ids->type!=GGML_TYPE_I32||ids->ne[0]!=8||ids->ne[1]!=down->ne[2]||ids->ne[2]!=1||ids->ne[3]!=1||ids->nb[0]!=4||
        !x||x->type!=GGML_TYPE_F32||x->ne[0]!=2048||x->ne[1]!=1||x->ne[2]!=ids->ne[1]||!ggml_is_contiguous(x)||
        !ggml_is_contiguous(down)||down->type!=GGML_TYPE_F32||down->ne[3]!=1||
        !ggml_backend_buffer_is_host(minicpm_buffer(ids))||!ggml_backend_buffer_is_host(minicpm_buffer(x)))return false;
    const auto wg=gate->src[0],wu=up->src[0],wd=down->src[0];
    if(!wg||!wu||!wd||sscanf(wg->name,"blk.%d.",&l)!=1||l<0||l>=27||
       !strstr(wg->name,"ffn_gate_exps")||!strstr(wu->name,"ffn_up_exps")||!strstr(wd->name,"ffn_down_exps")||
       wg->type!=GGML_TYPE_Q4_K||wu->type!=GGML_TYPE_Q4_K||(wd->type!=GGML_TYPE_Q4_K&&wd->type!=GGML_TYPE_Q6_K)||
       wg->ne[0]!=2048||wg->ne[1]!=512||!ggml_are_same_shape(wg,wu)||wd->ne[0]!=512||wd->ne[1]!=2048)return false;
    for(auto w:{wg,wu,wd}){
        auto b=minicpm_buffer(w);
        if(!b||!ggml_backend_buffer_is_host(b)||strstr(ggml_backend_buffer_name(b),"REPACK")||
           w->ne[2]!=256||w->ne[3]!=1||!ggml_is_contiguous(w)||!w->data||
           w->nb[2]!=(w->type==GGML_TYPE_Q4_K?576u:840u)*1024)return false;
    }
    int n=int(ids->ne[1]);
    if(!hot_v6_begin(l,n,wd->type==GGML_TYPE_Q6_K,wg->data,wu->data,wd->data,
        (const float*)x->data,ids->data,ids->nb[1],g.n_nodes==20?(const float*)g.nodes[4]->src[1]->data:nullptr,&j.map))return false;
    j.ids=*ids; j.ids.data=j.map.cold;
    j.ids.view_src=nullptr;j.ids.view_offs=0;
    j.ids.nb[1]=8*4;j.ids.nb[2]=j.ids.nb[3]=8*4*n;
    ggml_set_name(&j.ids,"v6_cold_ids");
    for(int i=0;i<4;i++){j.op[i]=*g.nodes[i];j.nodes[i]=&j.op[i];}
    j.op[0].src[2]=j.op[1].src[2]=j.op[3].src[2]=&j.ids;
    j.op[2].src[0]=&j.op[gate==g.nodes[0]?0:1];j.op[2].src[1]=&j.op[up==g.nodes[0]?0:1];
    j.op[3].src[1]=&j.op[2];
    return true;
}
// Read each hot rank directly out of pinned return storage. Never change rank order.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
static void h6_reduce(ggml_tensor *dst,const ggml_tensor *down,const ggml_tensor *weights,int ith,int nth,void *ctx){
    H6Local &j=*static_cast<H6Local*>(ctx);
    j.wait();
    const int m=int(down->ne[2])*32;
    for(int block=m*ith/nth;block<m*(ith+1)/nth;){
        const int t=block/32;
        const int last=std::min((t+1)*32,m*(ith+1)/nth);
        const float *rows[8];
        const auto w=(const float*)weights->data+t*8;
        for(int r=0;r<8;r++){
            const auto h=j.map.rows[t*8+r];
            rows[r]=h?h:(const float*)down->data+(t*8+r)*2048;
        }
        float *out=(float*)dst->data+t*2048;
        const int end=(last-t*32)*64;
        const unsigned mask=j.map.mode?j.map.prefix[t]:0;
        if(mask){
            const float *sum=j.map.sum[t];
            // Mode 1 supplies only a contiguous prefix. Remaining ranks are
            // appended in the same order as the original CPU implementation.
#pragma omp simd
            for(int i=(block-t*32)*64;i<end;i++){
                float a=sum[i];
                if(!(mask&1))a+=rows[0][i]*w[0];
                if(!(mask&2))a+=rows[1][i]*w[1];
                if(!(mask&4))a+=rows[2][i]*w[2];
                if(!(mask&8))a+=rows[3][i]*w[3];
                if(!(mask&16))a+=rows[4][i]*w[4];
                if(!(mask&32))a+=rows[5][i]*w[5];
                if(!(mask&64))a+=rows[6][i]*w[6];
                if(!(mask&128))a+=rows[7][i]*w[7];
                out[i]=a;
            }
            block=last;
            continue;
        }
#pragma omp simd
        for(int i=(block-t*32)*64;i<end;i++){
            float a=rows[0][i]*w[0];
            a+=rows[1][i]*w[1];a+=rows[2][i]*w[2];a+=rows[3][i]*w[3];
            a+=rows[4][i]*w[4];a+=rows[5][i]*w[5];a+=rows[6][i]*w[6];a+=rows[7][i]*w[7];out[i]=a;
        }
        block=last;
    }
}
static bool h6_try(ggml_backend_t backend,ggml_cgraph &g,enum ggml_status &status){
    H6Local j;
    if(!h6_submit(g,j))return false;
    ggml_cgraph local=g;local.nodes=j.nodes;
    ggml_tensor reduced;
    if(g.n_nodes==20){
        reduced=*g.nodes[19];
        reduced.op=GGML_OP_MAP_CUSTOM2;reduced.src[0]=&j.op[3];reduced.src[1]=g.nodes[4]->src[1];
        const ggml_map_custom2_op_params par={h6_reduce,GGML_N_TASKS_MAX,&j};
        ggml_set_op_params(&reduced,&par,sizeof(par));j.nodes[4]=&reduced;local.n_nodes=5;
    }
    status=ggml_backend_graph_compute_async(backend,&local);
    j.wait();
    if(g.n_nodes==4 && status==GGML_STATUS_SUCCESS){
        float *out=(float*)g.nodes[3]->data;
        for(int k=0;k<8*g.nodes[3]->ne[2];++k)if(j.map.rows[k])memcpy(out+2048*k,j.map.rows[k],2048*4);
    }
    hot_v6_release();
    return true;
}
