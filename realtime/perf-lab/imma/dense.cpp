#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <fstream>
#include <random>
#include <vector>
#include <stdexcept>

struct ggml_backend_cuda_context;
struct ggml_cuda_mm_fusion_args_host;
void ggml_cuda_mul_mat_q(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);
void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_cuda_mm_fusion_args_host *);
static void need(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
using Clock=std::chrono::steady_clock;
static void trial(ggml_backend_t dev,ggml_tensor *w,int n){
    auto *ctx=ggml_init({1024*1024,nullptr,true});
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,w->ne[0],n);
    auto *y=ggml_mul_mat(ctx,w,x);
    auto b=ggml_backend_alloc_ctx_tensors(ctx,dev);
    need(b,"allocation");
    auto &cuda=*static_cast<ggml_backend_cuda_context *>(dev->context);
    auto once=[&](int m){
        if(m)ggml_cuda_mul_mat_q(cuda,w,x,nullptr,y);
        else ggml_cuda_mul_mat_vec_q(cuda,w,x,nullptr,y,nullptr);
    };
    std::mt19937 rand(988);
    std::normal_distribution<float> dist;
    std::vector<float> inputs(ggml_nelements(x)),ref(ggml_nelements(y)),val(ref.size());
    double err=0,norm=0,maxabs=0;
    int discord=0;
    for(int seed=0;seed<8;++seed){
        for(auto &z:inputs) z=dist(rand);
        ggml_backend_tensor_set(x,inputs.data(),0,ggml_nbytes(x));
        for(int m=0;m<2;++m){
            ggml_backend_tensor_memset(y,0xff,0,ggml_nbytes(y));
            once(m);ggml_backend_synchronize(dev);
            ggml_backend_tensor_get(y,m?val.data():ref.data(),0,ggml_nbytes(y));
        }
        for(size_t j=0;j<val.size();++j){
            double d=std::abs(double(ref[j])-val[j]);need(std::isfinite(d),"nonfinite");
            err+=d*d;norm+=double(ref[j])*ref[j];maxabs=std::max(maxabs,d);
        }
        for(int j=0;j<n;++j){
            auto arg=[&](const std::vector<float> &v){
                auto first=v.begin()+j*w->ne[1];return std::max_element(first,first+w->ne[1])-first;
            };
            discord+=arg(ref)!=arg(val);
        }
    }
    std::vector<double> times[2];
    // Rotate twelve copies of each small tensor to avoid reusing just one
    // weight matrix in L2. The output head already exceeds the cache.
    int inner=w->ne[1]>50000?1:12;
    void *base=w->data;
    for(int r=0;r<36;++r)for(int i=0;i<2;++i){
        int mode=(i+r)%2;
        auto start=Clock::now();
        for(int k=0;k<inner;++k){
            w->data=static_cast<char*>(base)+ggml_nbytes(w)*k;
            once(mode);
        }
        w->data=base;
        ggml_backend_synchronize(dev);
        if(r>=5)times[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-start).count()/inner);
    }
    for(auto &v:times)std::sort(v.begin(),v.end());
    printf("%s,%s,%d,%zu,%.3f,%.3f,%.3f,%.3f,%.9g,%.9g,%d,%d\n",w->name,ggml_type_name(w->type),n,ggml_nbytes(w),
            times[0][15],times[1][15],times[0][27],times[1][27],std::sqrt(err/norm),maxabs,discord,n*8);
    fflush(stdout);ggml_backend_buffer_free(b);ggml_free(ctx);
}
int main(int argc,char **argv) try{
    need(argc==2,"model GGUF required");
    ggml_context *meta=nullptr;
    auto *g=gguf_init_from_file(argv[1],{true,&meta});
    need(g&&meta,"metadata");
    std::ifstream file(argv[1],std::ios::binary);
    auto dev=ggml_backend_cuda_init(0);need(dev,"cuda");
    puts("tensor,type,tokens,bytes,mmvq_us,mmq_us,mmvq_p90,mmq_p90,rel_l2,max_abs,argmax_diff,rows");
    for(const char *name:{"blk.0.attn_qkv.weight","blk.3.attn_q.weight","blk.0.ssm_out.weight","output.weight"}){
        auto id=gguf_find_tensor(g,name);need(id>=0,name);
        auto *ctx=ggml_init({1024*1024,nullptr,true});
        auto *orig=ggml_get_tensor(meta,name);
        int copies=orig->ne[1]>50000?1:12;
        auto *bank=ggml_new_tensor_3d(ctx,orig->type,orig->ne[0],orig->ne[1],copies);
        auto *w=ggml_view_2d(ctx,bank,orig->ne[0],orig->ne[1],orig->nb[1],0);ggml_set_name(w,name);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,dev);need(buf,"device buffer");
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        file.seekg(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,id));
        std::vector<char> tmp(16u<<20);
        for(size_t offset=0;offset<ggml_nbytes(w);offset+=tmp.size()){
            size_t size=std::min(tmp.size(),ggml_nbytes(w)-offset);
            file.read(tmp.data(),size);need(bool(file),"read");
            for(int j=0;j<copies;++j)ggml_backend_tensor_set(bank,tmp.data(),offset+j*ggml_nbytes(w),size);
        }
        for(int n:{1,3,8}) if(n==1||w->ne[1]<50000)trial(dev,w,n);
        ggml_backend_buffer_free(buf);ggml_free(ctx);
    }
    ggml_backend_free(dev);gguf_free(g);ggml_free(meta);
} catch(const std::exception &e){fprintf(stderr,"%s\n",e.what());return 1;}
