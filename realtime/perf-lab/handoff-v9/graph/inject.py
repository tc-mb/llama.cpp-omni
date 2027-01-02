"""Inject pinned one-token copies into the existing CUDA capture/eager path."""
from pathlib import Path


def inject(graph: str) -> str:
    def once(old: str, new: str) -> None:
        nonlocal graph
        if graph.count(old) != 1:
            raise ValueError(f"Expected one graph anchor: {old[:100]!r}")
        graph = graph.replace(old, new, 1)

    marker = "#ifdef USE_CUDA_GRAPH\nstatic bool ggml_cuda_graph_check_compability("
    once(marker, Path(__file__).with_name("mapped.inc").read_text() + "\n" + Path(__file__).with_name("plan.inc").read_text() + "\n" + marker)
    compute = "static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {"
    once(compute, compute + "\n    const h9_graph::Plan h9 = h9_graph::take(backend);")
    once("        graph_key = ggml_cuda_graph_key_for(cuda_ctx, cgraph);",
         "        graph_key = h9_graph::key(ggml_cuda_graph_key_for(cuda_ctx, cgraph), h9);")
    once("if (variant_keys) {\n            ggml_cuda_graph_limit_variants(",
         "if (variant_keys || h9.backend) {\n            ggml_cuda_graph_limit_variants(")

    for name in ("ggml_cuda_graph_update_required", "ggml_cuda_graph_evaluate_and_capture"):
        prefix = name + "(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, "
        once(prefix, prefix + "const h9_graph::Plan & h9, ")
        call = name + "(cuda_ctx, cgraph, "
        once(call, call + "h9, ")

    # One trailing cache record, owned and evicted with the graph. A hash
    # collision or a changed uid must never bypass the exact address check.
    once('''    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }''', '''    static_assert(GGML_MAX_SRC >= 9, "h9 transfer addresses");
    const size_t nprops = (size_t)cgraph->n_nodes + 1;
    const bool same_plan = graph->node_props.size() == nprops &&
        memcmp(graph->node_props.back().node_src_data_ptrs, h9.p, sizeof(h9.p)) == 0;
    if (same_plan && cgraph->uid != 0 && cgraph->uid == graph->uid) {
        return false;
    }
    graph->uid = cgraph->uid;
    if (!same_plan) {
        res = true;
        graph->node_props.resize(nprops);
        memcpy(graph->node_props.back().node_src_data_ptrs, h9.p, sizeof(h9.p));
    }''')

    # Capture copies only on the main stream, before any fork and after all
    # joins. On replay cudaGraphLaunch executes these nodes once by itself.
    begin = "        if (!use_cuda_graph || cuda_graph_update_required) {"
    once(begin, begin + '''
            if (h9.p[0]) {
                GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
                if(h9.p[8]) {
                    h9_graph::upload<<<4,128,0,cuda_ctx->stream()>>>((const uint4*)h9.p[0],(uint4*)h9.p[1]);
                    CUDA_CHECK(cudaGetLastError());
                } else CUDA_CHECK(cudaMemcpyAsync(h9.p[1], h9.p[0], 8192,
                                           cudaMemcpyHostToDevice, cuda_ctx->stream()));
            }''')
    end = """        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture"""
    once(end, '''            if (h9.backend) {
                GGML_ASSERT(!is_concurrent_event_active && cuda_ctx->curr_stream_no == 0);
                if(h9.p[8]) {
                    h9_graph::download<<<4,128,0,cuda_ctx->stream()>>>(
                        (const uint4*)h9.p[2], (const unsigned*)h9.p[4],(const unsigned*)h9.p[6],
                        (uint4*)h9.p[3], (unsigned*)h9.p[5],(unsigned*)h9.p[7]);
                    CUDA_CHECK(cudaGetLastError());
                } else for (int j = 0; j < 3; ++j) {
                    CUDA_CHECK(cudaMemcpyAsync(h9.p[3 + 2*j], h9.p[2 + 2*j],
                                               j == 0 ? 8192 : 32,
                                               cudaMemcpyDeviceToHost, cuda_ctx->stream()));
                }
            }
''' + end)
    return graph
