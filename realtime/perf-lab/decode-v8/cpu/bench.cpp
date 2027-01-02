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
int main(int argc,char **argv) try {
    require(hot_v6_cpu_ready()==6 && argc==2,"usage: bench model.gguf");
    ggml_context *ctx=nullptr;
    auto *meta=gguf_init_from_file(argv[1],{true,&ctx});
    require(meta&&ctx,"metadata unavailable");
    std::ifstream f(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();
    require(cpu,"CPU backend unavailable");
    int th=getenv("NTH")?atoi(getenv("NTH")):10;
    ggml_backend_cpu_set_n_threads(cpu,th);
    std::puts("layer,type,threads,n,mask,variant,p50_us,p95_us,checked_values");
    for(int l:{0,5}) {
        auto *wc=ggml_init({1u<<20,nullptr,true});
        ggml_tensor *w[3];
        std::string keys[]={"gate","up","down"};
        for(int i=0;i<3;i++){
            auto name="blk."+std::to_string(l)+".ffn_"+keys[i]+"_exps.weight";
            w[i]=ggml_dup_tensor(wc,ggml_get_tensor(ctx,name.c_str()));
            ggml_set_name(w[i],name.c_str());
        }
        auto wb=ggml_backend_alloc_ctx_tensors(wc,cpu);
        require(wb,"weight allocation failure");
        ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(auto *v:w){
            auto index=gguf_find_tensor(meta,v->name);
            f.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,index));
            f.read((char*)v->data,ggml_nbytes(v));require(bool(f),"read failed");
        }
        for(int n:{1,3})for(int mask:{0,1}) {
            auto *g=ggml_init({1u<<20,nullptr,true});
            auto *x=ggml_new_tensor_3d(g,GGML_TYPE_F32,2048,1,n);
            auto *ids=ggml_new_tensor_2d(g,GGML_TYPE_I32,8,n);
            ggml_set_name(ids,mask?"v6_cold_ids":"ordinary");
            auto *gate=ggml_mul_mat_id(g,w[0],x,ids);
            auto *up=ggml_mul_mat_id(g,w[1],x,ids);
            auto *glu=ggml_swiglu_split(g,gate,up);
            auto *down=ggml_mul_mat_id(g,w[2],glu,ids);
            auto *graph=ggml_new_graph_custom(g,32,false);
            ggml_build_forward_expand(graph,down);
            auto buf=ggml_backend_alloc_ctx_tensors(g,cpu);require(buf,"buf");
            std::vector<int> experts(256),idx(8*n);
            std::iota(experts.begin(),experts.end(),0);
            std::vector<float> input(2048*n),out(16384*n),ref(out.size());
            std::mt19937 rng(1660+l+n);
            std::normal_distribution<float> norm;
            const bool cold=getenv("COLD")!=nullptr;
            const int reps=mask?7:(n==1?151:41);
            const int modes=2;
            std::vector<double> times[modes];
            std::array<std::vector<float>,2> round;
            for(int arm=0; arm<(cold?modes:1);arm++){
            rng.seed(1660+l+n);norm.reset();std::iota(experts.begin(),experts.end(),0);
            for(int r=0;r<reps;r++){
                for(auto &z:input)z=norm(rng);
                if(!r)std::fill(input.begin(),input.end(),0.f);
                if(r%11==1)std::fill_n(input.begin(),256,0.f);
                for(int t=0;t<n;t++){
                    std::shuffle(experts.begin(),experts.end(),rng);
                    std::copy_n(experts.begin(),8,idx.begin()+t*8);
                }
                if(mask)for(int &v:idx)if(v%2==0 || r==0)v=-1;
                ggml_backend_tensor_set(ids,idx.data(),0,ggml_nbytes(ids));
                ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
                for(int m=0;m<(cold?1:modes);++m){
                    int j=cold ? ((arm+r+int(getenv("FLIP")!=nullptr))%modes) : (m+r)%modes;setenv("H8_CPU",std::to_string(j).c_str(),1);
                    ggml_backend_tensor_memset(down,0xff,0,ggml_nbytes(down));
                    auto start=std::chrono::steady_clock::now();
                    require(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"compute failed");
                    auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    times[j].push_back(us);
                    ggml_backend_tensor_get(down,out.data(),0,ggml_nbytes(down));
                    if(cold) {
                       if(!arm) round[0].insert(round[0].end(),out.begin(),out.end());
                       else require(!std::memcmp(round[0].data()+r*out.size(),out.data(),ggml_nbytes(down)),"bit parity cold");
                    } else if(!m)ref=out;
                    else require(!std::memcmp(ref.data(),out.data(),ggml_nbytes(down)),"bit parity failed");
                }
            }
            }
            for(int j=0;j<modes;j++){
                auto &v=times[j];std::sort(v.begin(),v.end());
                printf("%d,%s,%d,%d,%d,%d,%.3f,%.3f,%zu\n",l,ggml_type_name(w[2]->type),th,n,mask,j,v[reps/2],v[reps*95/100],out.size()*reps);
            }
            ggml_backend_buffer_free(buf);ggml_free(g);
        }
        ggml_backend_buffer_free(wb);ggml_free(wc);
    }
    ggml_backend_free(cpu);gguf_free(meta);ggml_free(ctx);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
