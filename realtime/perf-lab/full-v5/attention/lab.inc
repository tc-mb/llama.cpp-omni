    if(dst->src[0]->ne[0]==256 && dst->src[0]->ne[1]<=4 && getenv("FA6_TRACE")){
        fprintf(stderr,"[fa6] %s",dst->name);
        for(auto x:{dst->src[0],dst->src[1],dst->src[2],dst->src[3],dst}){
            if(!x)continue;
            fprintf(stderr," | %s %ldx%ldx%ldx%ld %zu,%zu,%zu,%zu align=%zu",ggml_type_name(x->type),
                    x->ne[0],x->ne[1],x->ne[2],x->ne[3],x->nb[0],x->nb[1],x->nb[2],x->nb[3],(size_t)x->data%256);
        }
        fprintf(stderr,"\n");
    }
