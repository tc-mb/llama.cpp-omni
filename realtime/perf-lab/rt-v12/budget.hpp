#pragma once
#include <cstddef>
#include <limits>
namespace rt12 {
// Two.tsv is a prefix of each layer of wide.tsv. The budget applies only to the
// incremental slots. Before seeding, discard the lowest prior-hit/byte tail.
// Never resize a table after its first GPU address is published.
constexpr int basecap[27]={12,9,11,15,14,20,17,14,23,19,18,21,23,17,24,23,21,26,27,19,22,23,19,17,24,20,24};
template<class Table> std::size_t shrink(Table &layers,std::size_t budget) {
    std::size_t bytes=0;
    for (int l=0;l<27;++l)bytes+=std::size_t(layers[l].size)*layers[l].cap;
    while (bytes>budget){
        int worst=-1;
        double min_gain=std::numeric_limits<double>::infinity();
        for (int l=0;l<27;++l){
            auto &a=layers[l];
            if(a.cap<=basecap[l])continue;
            double gain=a.score[a.id[a.cap-1]]/a.size;
            if(gain<=min_gain){worst=l;min_gain=gain;}
        }
        if(worst<0)break;
        auto &a=layers[worst];
        --a.cap;
        a.slot[a.id[a.cap]]=-1;
        a.id[a.cap]=-1;
        bytes-=std::size_t(a.size);
    }
    return bytes;
}
}
