// Count routed slots at the existing CPU hand-off. Only built for the test scheduler.
// One file per server; rows follow llama forward order. No extra CUDA work.
static void hot_v5_observe(const ggml_backend_sched_split * split) {
    static const char * path = getenv("OMNI_HOT_TRACE");
    if (!path || !*path) return;
    static FILE * output = fopen(path, "wbx");
    static bool warned = false;
    if (!output) {
        if (!warned) fprintf(stderr, "[hot-v5] trace file unavailable\n");
        warned=true;
        return;
    }
    const ggml_tensor * op=split->graph.nodes[0];
    const ggml_tensor * wt=op->src[0];
    ggml_tensor * ids=op->src[2];
    int layer=-1;
    if (!ids || !wt || ids->type!=GGML_TYPE_I32 || ids->ne[0]!=8 ||
        !ids->data || !minicpm_buffer(ids) ||
        !ggml_backend_buffer_is_host(minicpm_buffer(ids)) ||
        ids->ne[1]<1 || ids->ne[1]>1024 || ids->ne[2]!=1 || ids->ne[3]!=1 ||
        wt->ne[2]<=0 || wt->ne[2]>256 || sscanf(wt->name,"blk.%d.",&layer)!=1 || layer<0 || layer>=40) {
        if (!warned) fprintf(stderr,"[hot-v5] skipped wt=%s ids=%s\n", wt?wt->name:"null",ids?ids->name:"null");
        warned=true;
        return;
    }
    // In the lab max count fits uint16_t even for an invalid repeated route.
    uint16_t data[260] = {0x4856, (uint16_t)layer, (uint16_t)ids->ne[1], (uint16_t)wt->ne[2]};
    for (int64_t t=0; t<ids->ne[1]; ++t) {
        for (int k=0; k<8; ++k) {
            int32_t id;
            memcpy(&id, (const char *)ids->data+t*ids->nb[1]+k*ids->nb[0], sizeof(id));
            if (id<0 || id>=wt->ne[2]) {
                if (!warned) fprintf(stderr,"[hot-v5] invalid id %d, layer %d\n",id,layer);
                warned=true;
                return;
            }
            ++data[4+id];
        }
    }
    if (fwrite(data,sizeof(data),1,output)!=1 && !warned) {
        fprintf(stderr,"[hot-v5] trace write failed\n");
        warned=true;
    }
    if (layer==26) fflush(output);
}
