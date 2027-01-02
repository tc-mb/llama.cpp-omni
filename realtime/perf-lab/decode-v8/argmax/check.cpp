// CPU only. Real FC masks, no model or session.
#include "omni_fc_protocol.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
struct omni_context {
    omni::fc::TokenIdTable fc_token_ids;
    std::vector<int32_t> fc_control_ids;
};
#include "argmax.inc"
using namespace omni::fc;
constexpr int N=248168,F=N-128;
int reference(const omni_context &c,const StepOptions &o,const float *x) {
    std::vector<float> t(x,x+N);
    apply_logit_mask(t.data(),N,mask_spec(c.fc_token_ids,o),c.fc_control_ids);
    return int(std::max_element(t.begin(),t.end())-t.begin());
}
static void require(bool good) { if(!good) std::abort(); }
int main(){
    std::mt19937 r(4352);
    omni_context c;
    for(int i=0;i<kTokenCount;++i)c.fc_token_ids[i]=F+i;
    for(int i=0;i<100;i+=2)c.fc_control_ids.push_back(F+i);
    std::vector<float> storage(N+24);
    std::vector<float> saved(N);
    std::array<StepOptions,4> opts;
    opts[0].add_model(Sym::Ordinary);
    opts[1].add_model(Sym::Ordinary); opts[1].add_model(Sym::ToolCallEnd);
    opts[2].add_model(Sym::NoAction);opts[2].add_model(Sym::ThinkStart);opts[2].add_model(Sym::ToolCallStart);
    std::uniform_real_distribution<float> rng(-10.0f,10.0f);
    int checked=0;
    for (int test=0;test<64;test++){
        auto *x=storage.data()+(test%16);
        for(int i=0;i<N;++i)x[i]=rng(r);
        switch(test%16){
        case 0: std::fill_n(x,N,-INFINITY);break;
        case 1: std::fill_n(x,N,NAN);break;
        case 2: x[0]=NAN; x[N-1]=INFINITY;break;
        case 3: x[3]=NAN; x[10]=x[8888]=x[8812]=INFINITY;break;
        case 4: std::fill_n(x,N,-0.0f);x[214]=+0.0f;break;
        case 5: x[F-1]=x[N-1]=INFINITY;break;
        case 6: x[N-1]=INFINITY;break;
        case 7: x[F+39]=x[F+44]=INFINITY;break;
        case 8: x[23]=x[71]=x[64]=15.0f;break;
        case 9: for(int i=0;i<N;++i)x[i]=float(i%5);break;
        case 10: for(int i=0;i<N;++i){uint32_t z=r();std::memcpy(x+i,&z,4);}break;
        case 11: x[token_id(c.fc_token_ids,Sym::ToolCallEnd)]=INFINITY;break;
        case 12: x[token_id(c.fc_token_ids,Sym::ThinkStart)]=NAN;break;
        case 13: x[F-40]=x[N-1]=INFINITY;break;
        default:break;
        }
        std::memcpy(saved.data(),x,N*4);
        for(const auto &o:opts) {
            int a=reference(c,o,x),b=rt8_argmax(&c,o,x,N);
            if(a!=b) {std::fprintf(stderr,"Mismatch at case %d: %d vs %d\n",test,a,b);return 1;}
            require(!std::memcmp(saved.data(),x,N*4));++checked;
        }
    }
    auto *x=storage.data();
    require(rt8_argmax(&c,opts[0],x,N-1)==-1);
    require(rt8_argmax(&c,opts[0],nullptr,N)==-1);
    c.fc_control_ids.push_back(F-1);require(rt8_argmax(&c,opts[0],x,N)==-1);c.fc_control_ids.pop_back();
    c.fc_token_ids[0]=-1;require(rt8_argmax(&c,opts[0],x,N)==-1);c.fc_token_ids[0]=F;
    std::printf("rows=%d mismatches=0 guard_tests=4 changed_inputs=0\n",checked);
    using clk=std::chrono::steady_clock;
    volatile int sink=0;
    for(int k:{1,2}){
        std::vector<double> times[2];
        for(int i=-2;i<51;++i)for(int j=0;j<2;++j){
            int a=(i+j)&1;
            auto start=clk::now();
            sink^=a?rt8_argmax(&c,opts[k],x,N):reference(c,opts[k],x);
            if(i>=0)times[a].push_back(std::chrono::duration<double,std::micro>(clk::now()-start).count());
        }
        for(auto &t:times)std::sort(t.begin(),t.end());
        std::printf("ordinary=%d reps=51 old_us=%.3f new_us=%.3f\n",k==1,times[0][25],times[1][25]);
    }
    return sink!=0;
}
