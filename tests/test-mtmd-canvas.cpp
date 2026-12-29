#include "minicpmv-canvas.h"
#include "llama-cpp.h"

#include <cstdlib>

static void check_frame(const minicpmv_canvas & c, int origin) {
    int last = origin - 1;
    for (size_t i = 0; i < c.points.size(); ++i) {
        const auto p = c.position(origin, i);
        GGML_ASSERT(int(p.z) == origin);
        GGML_ASSERT(int(p.t) == last || int(p.t) == last + 1);
        last = p.t;
    }
    GGML_ASSERT(last == origin + c.span() - 1);
}

// Optional model-backed regression: exercise the projector's actual X/Y dispatch,
// not just the canvas arithmetic. The LLM only needs its metadata and vocabulary.
static void check_projector(const char * model, const char * projector, int downsample) {
    GGML_ASSERT(downsample == 16 || downsample == 4);
    const int side = downsample == 16 ? 8 : 16;
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.use_mmap = false; // mapped weight buffers require real allocations
    mp.n_gpu_layers = 0;
    llama_model_ptr m(llama_model_load_from_file(model, mp));
    GGML_ASSERT(m);
    auto vp = mtmd_context_params_default();
    vp.use_gpu = false;
    vp.warmup = false;
    mtmd::context_ptr v(mtmd_init_from_file(projector, m.get(), vp));
    GGML_ASSERT(v);
    std::vector<unsigned char> rgb(448*448*3);
    mtmd::bitmap_ptr image(mtmd_bitmap_init(448, 448, rgb.data()));
    const mtmd_bitmap * images[] = {image.get()};
    const mtmd_input_text text{mtmd_default_marker(), false, true};
    for (bool framed : {false, true}) {
        mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
        const auto tokenize = framed ? mtmd_tokenize_for_decode : mtmd_tokenize;
        GGML_ASSERT(tokenize(v.get(), chunks.get(), &text, images, 1) == 0);
        GGML_ASSERT(mtmd_input_chunks_size(chunks.get()) == (framed ? 2u : 3u));
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), 1);
        const auto * it = mtmd_input_chunk_get_tokens_image(chunk);
        GGML_ASSERT(it && mtmd_input_chunk_get_n_tokens(chunk) == size_t(side*side + 2*framed));
        const auto p = mtmd_image_tokens_get_decoder_pos(it, framed ? 6 : 7, side + framed);
        GGML_ASSERT(p.x == 6 && p.y == 7 && p.z == 6);
        GGML_ASSERT(mtmd_input_chunk_get_n_pos(chunk) == (framed ? side + 1 : 1));
    }

    // A prompt ending with a sliced image has no trailing text chunk. The
    // overview and four crops share one canvas, including the row separator.
    rgb.resize(896*896*3);
    image.reset(mtmd_bitmap_init(896, 896, rgb.data()));
    images[0] = image.get();
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    GGML_ASSERT(mtmd_tokenize_for_decode(v.get(), chunks.get(), &text, images, 1) == 0);
    GGML_ASSERT(mtmd_input_chunks_size(chunks.get()) == 2);
    mtmd::input_chunk_ptr frame(mtmd_input_chunk_copy(mtmd_input_chunks_get(chunks.get(), 1)));
    chunks.reset();
    const size_t tile = side*side + 2;
    GGML_ASSERT(mtmd_input_chunk_get_n_tokens(frame.get()) == 5*tile + 1);
    GGML_ASSERT(mtmd_input_chunk_get_n_pos(frame.get()) == 2*side + 1);
    const auto * it = mtmd_input_chunk_get_tokens_image(frame.get());
    const auto nl = mtmd_image_tokens_get_decoder_pos(it, 6, 3*tile);
    const auto next = mtmd_image_tokens_get_decoder_pos(it, 6, 3*tile + 1);
    GGML_ASSERT(nl.x == uint32_t(6 + 2*side) && nl.y == uint32_t(6 + side - 1));
    GGML_ASSERT(next.x == 6 && next.y == uint32_t(6 + side) && next.z == 6);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 1 || argc == 4);
    if (argc == 4) {
        check_projector(argv[1], argv[2], std::atoi(argv[3]));
    }
    // A 448x448 image: 32x32 patches, with the two supported merge factors.
    for (int n : { 8, 16 }) {
        minicpmv_canvas c;
        c.width = c.height = n;
        c.overview(n, n, 10, 11);
        GGML_ASSERT(c.points.size() == size_t(n*n + 2));
        GGML_ASSERT(c.position(0, 0).x == 0);
        GGML_ASSERT(c.position(6, 0).x == 5);
        GGML_ASSERT(c.position(6, 1 + n).x == 6 && c.position(6, 1 + n).y == 7);
        GGML_ASSERT(c.position(6, n*n + 1).y == uint32_t(6 + n));
        check_frame(c, 6);
    }

    // Two rows of two non-square crops. The overview spans the full canvas.
    minicpmv_canvas c;
    c.width = 6;
    c.height = 4;
    c.overview(3, 2, 10, 11);
    for (int i = 0; i < 4; ++i) {
        c.slice(i % 2, i / 2, 3, 2, 12, 13, 14);
    }
    GGML_ASSERT(c.span() == 7 && c.points.size() == 41);
    GGML_ASSERT(c.points[2].x == 2 && canvas_scale(1, 3, 8) == 4); // 2.5, 3.5
    GGML_ASSERT(c.points[6].x == 5 && c.points[6].y == 3);
    GGML_ASSERT(c.points[7].marker == 11 && c.points[7].x == 6 && c.points[7].y == 4);
    GGML_ASSERT(c.points[8].marker == 12 && c.points[9].marker == LLAMA_TOKEN_NULL);
    GGML_ASSERT(c.points[16].x == 3 && c.points[16].y == 0);
    GGML_ASSERT(c.points[24].marker == 14 && c.points[24].x == 6 && c.points[24].y == 1);
    GGML_ASSERT(c.points[25].marker == 12 && c.points[25].x == 0 && c.points[25].y == 2);
    GGML_ASSERT(c.points.back().marker == 13 && c.points.back().x == 5 && c.points.back().y == 3);
    check_frame(c, 29);
    return 0;
}
