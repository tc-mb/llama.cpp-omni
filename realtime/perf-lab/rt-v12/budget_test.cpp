#include "budget.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using Size = std::size_t;
struct Layer {
    int size=0, cap=0, slot[256], id[256];
    double score[256]{};
    Layer() { std::fill_n(slot,256,-1); std::fill_n(id,256,-1); }
};
using Table = std::array<Layer,27>;
using Hits = std::array<std::array<int,256>,27>;
static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
static Size read_plan(const char* path, Table& tab, Hits& hits, int target) {
    std::ifstream f(path);
    check(f.good(),"cannot open plan");
    int count=0;
    Size total=0;
    for(int l=0;l<27;++l){
        auto& a=tab[l];
        for(int i=0;i<256;++i){
            int x,e,n,s,h;
            check(bool(f>>x>>e>>n>>s>>h),"missing row");
            check(x==l && e==i && n>0 && (i==0 || a.size==n) &&
                  s>=-1 && s<256 && h>=0,"invalid plan row");
            a.size=n;
            a.slot[i]=s;
            hits[l][i]=h;
            a.score[i]=h/89552.0;
            if(s<0) continue;
            check(a.id[s]==-1,"duplicate slot");
            a.id[s]=i;
            ++a.cap; ++count;
            total+=Size(n);
        }
        for(int i=0;i<256;++i) check((a.id[i]>=0)==(i<a.cap),"non-contiguous plan");
    }
    f>>std::ws;
    check(f.eof() && count==target,"unexpected plan length or slot count");
    return total;
}
struct Extra {int layer,slot,bytes,hits;};
int main(int argc,char**argv)try{
    check(argc==3,"arguments: two.tsv wide.tsv");
    Table base,wide;
    Hits h0{},h1{};
    const Size low=read_plan(argv[1],base,h0,522);
    const Size high=read_plan(argv[2],wide,h1,797);
    check(h0==h1 && low==974757888ULL && high==1496776704ULL,"fixture mismatch");
    std::vector<Extra> extras;
    for(int l=0;l<27;++l){
        const auto &a=base[l],&b=wide[l];
        check(a.size==b.size && a.cap<=b.cap,"incompatible layers");
        for(int s=0;s<a.cap;++s)check(a.id[s]==b.id[s],"base is not a prefix");
        for(int s=a.cap;s<b.cap;++s)extras.push_back({l,s,b.size,h1[l][b.id[s]]});
    }
    // Independent oracle. Exact integer comparisons, sorted forwards, no shrinking.
    std::sort(extras.begin(),extras.end(),[](const Extra& a,const Extra& b){
        int64_t f=int64_t(a.hits)*b.bytes, g=int64_t(b.hits)*a.bytes;
        if(f!=g)return f>g;
        return a.layer!=b.layer?a.layer<b.layer:a.slot<b.slot;
    });
    std::vector<Size> thresholds{low};
    for(auto e:extras)thresholds.push_back(thresholds.back()+e.bytes);
    check(thresholds.back()==high,"prefix sums");
    std::set<Size> budgets={0,1,std::numeric_limits<Size>::max()};
    for(Size b:thresholds){budgets.insert(b-1);budgets.insert(b);budgets.insert(b+1);}
    std::mt19937_64 rng(121212);
    for(int i=0;i<512;++i)budgets.insert(low+rng()%(high-low));
    std::set<int> counts;
    Size prev=0;
    for(Size budget:budgets){
        int added=int(std::upper_bound(thresholds.begin(),thresholds.end(),budget)-thresholds.begin())-1;
        added=std::max(added,0);
        int expected[27];
        for(int l=0;l<27;++l)expected[l]=base[l].cap;
        for(int j=0;j<added;++j)++expected[extras[j].layer];
        Table actual=wide;
        const Size used=rt12::shrink(actual,budget);
        check(used==thresholds[added] && used>=prev && used>=low && used<=high,"byte target");
        check(budget<low?used==low:used<=budget,"budget exceeded");
        Size sum=0;int count=0;
        for(int l=0;l<27;++l){
            const auto &a=actual[l],&b=wide[l];
            check(a.cap==expected[l] && a.cap>=base[l].cap && a.cap<=b.cap && a.size==b.size,"layer bounds or priority");
            sum+=Size(a.size)*a.cap;
            count+=a.cap;
            for(int i=0;i<256;++i){
                const int slot=b.slot[i]<a.cap?b.slot[i]:-1;
                check(a.id[i]==(i<a.cap?b.id[i]:-1),"sparse or stale id");
                check(a.slot[i]==slot && (slot<0 || a.id[slot]==i),"inverse map");
                check(base[l].slot[i]<0 || a.slot[i]==base[l].slot[i],"base expert lost");
                check(a.score[i]==b.score[i],"mutated prior");
            }
        }
        check(sum==used && count==522+added,"returned byte or slot count");
        check(rt12::shrink(actual,budget)==used,"unstable repeated shrink");
        check(rt12::shrink(actual,high)==used,"unexpected regrowth");
        counts.insert(count);
        prev=used;
    }
    check(counts.size()==276,"missing slot counts");
    std::printf("PASS budgets=%zu distinct_counts=%zu min_slots=522 max_slots=797 base_bytes=%zu max_bytes=%zu layers=27\n",
                budgets.size(),counts.size(),low,high);
    return 0;
}catch(const std::exception& e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
