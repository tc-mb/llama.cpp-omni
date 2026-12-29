# llama.cpp for CANN

 - [Background](#background)
 - [News](#news)
 - [OS](#os)
 - [Hardware](#hardware)
 - [Model Supports](#model-supports)
 - [DataType Supports](#datatype-supports)
 - [Docker](#docker)
 - [Linux](#linux)
 - [Environment variable setup](#environment-variable-setup)
 - [TODO](#todo)


## Background

**Ascend NPU** is a range of AI processors using Neural Processing Unit. It will efficiently handle matrix-matrix multiplication, dot-product and scalars.

**CANN** (Compute Architecture for Neural Networks) is a heterogeneous computing architecture for AI scenarios, providing support for multiple AI frameworks on the top and serving AI processors and programming at the bottom. It plays a crucial role in bridging the gap between upper and lower layers, and is a key platform for improving the computing efficiency of Ascend AI processors. Meanwhile, it offers a highly efficient and easy-to-use programming interface for diverse application scenarios, allowing users to rapidly build AI applications and services based on the Ascend platform.

**Llama.cpp + CANN**

The llama.cpp CANN backend is designed to support Ascend NPU. It utilize the ability of AscendC and ACLNN which are integrated to CANN Toolkit and kernels to using Ascend NPU directly.

## News

- 2024.11
  - Support F16 and F32 data type model for Ascend 310P NPU.
- 2024.8
  - Support `Q4_0` and `Q8_0` data type for Ascend NPU.
- 2024.7
  - Create CANN backend for Ascend NPU.

## OS

| OS      | Status  | Verified                                       |
|:-------:|:-------:|:----------------------------------------------:|
| Linux   | Support | Ubuntu 22.04, OpenEuler22.03                   |


## Hardware

### Ascend NPU

You can retrieve your Ascend device IDs using the following command:

```sh
lspci -n | grep -Eo '19e5:d[0-9a-f]{3}' | cut -d: -f2
```

**Devices**

| Device Id | Product Series | Product Models | Chip Model | Verified Status |
|:---------:|----------------|----------------|:----------:|:---------------:|
|    d803   | Atlas A3 Train |                |    910C    |                 |
|    d803   | Atlas A3 Infer |                |    910C    |                 |
|    d802   | Atlas A2 Train |                |    910B    |                 |
|    d802   | Atlas A2 Infer | Atlas 300I A2  |    910B    |     Support     |
|    d801   | Atlas Train    |                |     910    |                 |
|    d500   | Atlas Infer    | Atlas 300I Duo |    310P    |     Support     |

*Notes:*

- If you have trouble with Ascend NPU device, please create a issue with **[CANN]** prefix/tag.
- If you run successfully with your Ascend NPU device, please help update the upper table.


## Model Supports

<details>
<summary>Text-only</summary>

| Model Name                  | FP16  | Q4_0 | Q8_0 |
|:----------------------------|:-----:|:----:|:----:|
| Llama-2                     |   √   |   √  |   √  |
| Llama-3                     |   √   |   √  |   √  |
| Mistral-7B                  |   √   |   √  |   √  |
| Mistral MOE                 |   √   |   √  |   √  |
| DBRX                        |   -   |   -  |   -  |
| Falcon                      |   √   |   √  |   √  |
| Chinese LLaMA/Alpaca        |   √   |   √  |   √  |
| Vigogne(French)             |   √   |   √  |   √  |
| BERT                        |   x   |   x  |   x  |
| Koala                       |   √   |   √  |   √  |
| Baichuan                    |   √   |   √  |   √  |
| Aquila 1 & 2                |   √   |   √  |   √  |
| Starcoder models            |   √   |   √  |   √  |
| Refact                      |   √   |   √  |   √  |
| MPT                         |   √   |   √  |   √  |
| Bloom                       |   √   |   √  |   √  |
| Yi models                   |   √   |   √  |   √  |
| stablelm models             |   √   |   √  |   √  |
| DeepSeek models             |   x   |   x  |   x  |
| Qwen models                 |   √   |   √  |   √  |
| PLaMo-13B                   |   √   |   √  |   √  |
| Phi models                  |   √   |   √  |   √  |
| PhiMoE                      |   √   |   √  |   √  |
| GPT-2                       |   √   |   √  |   √  |
| Orion                       |   √   |   √  |   √  |
| InternlLM2                  |   √   |   √  |   √  |
| CodeShell                   |   √   |   √  |   √  |
| Gemma                       |   √   |   √  |   √  |
| Mamba                       |   √   |   √  |   √  |
| Xverse                      |   √   |   √  |   √  |
| command-r models            |   √   |   √  |   √  |
| Grok-1                      |   -   |   -  |   -  |
| SEA-LION                    |   √   |   √  |   √  |
| GritLM-7B                   |   √   |   √  |   √  |
| OLMo                        |   √   |   √  |   √  |
| OLMo 2                      |   √   |   √  |   √  |
| OLMoE                       |   √   |   √  |   √  |
| Granite models              |   √   |   √  |   √  |
| GPT-NeoX                    |   √   |   √  |   √  |
| Pythia                      |   √   |   √  |   √  |
| Snowflake-Arctic MoE        |   -   |   -  |   -  |
| Smaug                       |   √   |   √  |   √  |
| Poro 34B                    |   √   |   √  |   √  |
| Bitnet b1.58 models         |   √   |   x  |   x  |
| Flan-T5                     |   √   |   √  |   √  |
| Open Elm models             |   x   |   √  |   √  |
| chatGLM3-6B + ChatGLM4-9b +  GLMEdge-1.5b + GLMEdge-4b    |   √   |   √  |   √  |
| GLM-4-0414                  |   √   |   √  |   √  |
| SmolLM                      |   √   |   √  |   √  |
| EXAONE-3.0-7.8B-Instruct    |   √   |   √  |   √  |
| FalconMamba Models          |   √   |   √  |   √  |
| Jais Models                 |   -   |   x  |   x  |
| Bielik-11B-v2.3             |   √   |   √  |   √  |
| RWKV-6                      |   -   |   √  |   √  |
| QRWKV-6                     |   √   |   √  |   √  |
| GigaChat-20B-A3B            |   x   |   x  |   x  |
| Trillion-7B-preview         |   √   |   √  |   √  |
| Ling models                 |   √   |   √  |   √  |

</details>

<details>
<summary>Multimodal</summary>

| Model Name                  | FP16  | Q4_0 | Q8_0 |
|:----------------------------|:-----:|:----:|:----:|
| LLaVA 1.5 models, LLaVA 1.6 models      |   x   |   x  |   x  |
|  BakLLaVA                   |   √   |   √  |   √  |
|  Obsidian                   |   √   |   -  |   -  |
|  ShareGPT4V                 |   x   |   -  |   -  |
|  MobileVLM 1.7B/3B models   |   -   |   -  |   -  |
|  Yi-VL                      |   -   |   -  |   -  |
|  Mini CPM                   |   √   |   √  |   √  |
|  Moondream                  |   √   |   √  |   √  |
|  Bunny                      |   √   |   -  |   -  |
|  GLM-EDGE                   |   √   |   √  |   √  |
|  Qwen2-VL                   |   √   |   √  |   √  |

</details>



## DataType Supports

| DataType               | 910B    | 310P    |
|:----------------------:|:-------:|:-------:|
| FP16                   | Support | Support |
| Q8_0                   | Support | Partial |
| Q4_0                   | Support | Partial |
| BF16                   | Support |         |

> **310P note**
> - `Q8_0`: data transform / buffer path is implemented, and `GET_ROWS` is supported, but quantized `MUL_MAT` / `MUL_MAT_ID` are not supported.
> - `Q4_0`: data transform / buffer path is implemented, but quantized `MUL_MAT` / `MUL_MAT_ID` are not supported.
> - Q3_K, Q4_K and Q6_K use a separate, [opt-in path](#optional-k-quant-kernels) on 310P.
> - The same option can widen contiguous 2-D BF16 weights for F32 `MUL_MAT`. It does not enable native BF16 arithmetic.

## Docker

### Build Images
You can get a image with llama.cpp in one command.
```sh
docker build -t llama-cpp-cann -f .devops/llama-cli-cann.Dockerfile .
```

### Run container

```sh
# Find all cards.
npu-smi info

# Select the cards that you want to use, make sure these cards are not used by someone.
# Following using cards of device0.
docker run --name llamacpp \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /PATH_TO_YOUR_MODELS/:/app/models \
  -it llama-cpp-cann \
  -m /app/models/MODEL_PATH \
  -ngl 32 \
  -p "Building a website can be done in 10 simple steps:"
```

*Notes:*

- You may need to install Ascend Driver and firmware on the **host** machine *(Please refer to the [Linux configuration](#linux) for details)*.

## Linux

### I. Setup Environment

1. **Configure Ascend user and group**

    ```sh
    sudo groupadd HwHiAiUser
    sudo useradd -g HwHiAiUser -d /home/HwHiAiUser -m HwHiAiUser -s /bin/bash
    sudo usermod -aG HwHiAiUser $USER
    ```

2. **Install dependencies**

    **Ubuntu/Debian:**
    ```sh
    sudo apt-get update
    sudo apt-get install -y gcc python3 python3-pip linux-headers-$(uname -r)
    ```

    **RHEL/CentOS:**
    ```sh
    sudo yum makecache
    sudo yum install -y gcc python3 python3-pip kernel-headers-$(uname -r) kernel-devel-$(uname -r)
    ```

3. **Install CANN (driver + toolkit)**

    > The `Ascend-cann` package includes both the driver and toolkit.
    > `$ARCH` can be `x86_64` or `aarch64`, `$CHIP` can be `910b` or `310p`.

    ```sh
    wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%208.5.T63/Ascend-cann_8.5.0_linux-$ARCH.run
    sudo bash ./Ascend-cann_8.5.0_linux-$ARCH.run --install

    wget https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%208.5.T63/Ascend-cann-$CHIP-ops_8.5.0_linux-$ARCH.run
    sudo bash ./Ascend-cann-$CHIP-ops_8.5.0_linux-$ARCH.run --install
    ```

4. **Verify installation**

    ```sh
    npu-smi info
    ```

    If device information is displayed correctly, the driver is functioning properly.

    ```sh
    # Set environment variables (adjust path if needed)
    source /usr/local/Ascend/cann/set_env.sh

    python3 -c "import acl; print(acl.get_soc_name())"
    ```

    If the command outputs the chip model, the installation was successful.

### II. Build llama.cpp

```sh
cmake -B build -DGGML_CANN=on -DCMAKE_BUILD_TYPE=release
cmake --build build --config release
```

#### Optional K-quant kernels

`GGML_CANN_KQUANTS` builds an Ascend C K-quant kernel suite with `bisheng` for
A2/A3 (`dav-2201`), 950PR (`dav-3510`) or 310P (`dav-2002`). Eager mode
(`-DUSE_ACL_GRAPH=OFF`) is required on A2/A3/310P; Ascend 950PR supports both
`-DUSE_ACL_GRAPH=OFF` and `-DUSE_ACL_GRAPH=ON`.
Use the exact SoC reported by `aclrtGetSocName()`, not a generic name from
`npu-smi` such as `Ascend910` or `Ascend950PR`. For A2, substitute your
910B variant (e.g. `-DSOC_TYPE=Ascend910B3`) for the A3 example below. The A2
build has been checked with CANN 9.2.2; on-device inference is not yet verified.

```sh
cmake -S . -B build-a3 -DGGML_CANN=ON -DSOC_TYPE=Ascend910_9382 \
    -DGGML_CANN_KQUANTS=ON -DUSE_ACL_GRAPH=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-a3 --target test-backend-ops llama-completion
build-a3/bin/test-backend-ops test -b CANN0 -o GET_ROWS -p 'n=2048,m=17,r=7|n=100352,m=3,r=2' -j 1
build-a3/bin/test-backend-ops test -b CANN0 -o MUL_MAT_ID -p 'n_mats=256,.*m_v=24|padded_expert_blocks' -j 1
build-a3/bin/test-backend-ops test -b CANN0 -o MUL_MAT_F32_GATE -j 1
```

The launch grid is capped by the device's vector core count on A2/A3/950PR and by
its AI Core count on 310P. On A2 and 950PR this option
also disables downcasting for F32 × F32 matmul to preserve MoE routing precision.
The kernel keeps Q3_K/Q4_K/Q6_K weights in GGUF layout. It unpacks 2048 values per
tile and uses up to 64 MiB of temporary F32 weights per matrix operation, in addition
to ACLNN workspace. It supports dense 2-D `MUL_MAT`, routed `MUL_MAT_ID` with packed
rows and a possibly padded expert stride, and `GET_ROWS` with vector indices and a
row width divisible by 2048. An expert must fit in the temporary buffer and each
matrix must contain whole tiles. Unsupported layouts still require CPU fallback.
The input embedding normally stays on the host. For a supported embedding, use
`-ot '^token_embd[.]weight$=CANN0'` to place it on the selected device too.
Check actual device placement and nonzero test counts; an unsupported test may be skipped.

**950PR (tested on Ascend950PR_9579 with CANN 9.2.2).** Use
`-DSOC_TYPE=Ascend950PR_9579` (or your exact `Ascend950PR_95xx` variant) and a
separate `build-950pr` directory. Both `-DUSE_ACL_GRAPH=ON` and
`-DUSE_ACL_GRAPH=OFF` (default) are supported with `-DGGML_CANN_KQUANTS=ON` on 950PR.
The three commands above should run 6, 5 and 2 tests respectively on CANN0.
This target does not enable K-quants on 950DT.

On 950PR, K-quant support includes register-based SIMD unpacking for `Q3_K`,
`Q4_K` and `Q6_K`, fused single-token K-quant GEMV
([`GGML_CANN_KQUANT_GEMV`](#ggml_cann_kquant_gemv), enabled by default with zero
weight-cache HBM overhead), and optional grouped MoE prefill
([`GGML_CANN_KQUANT_FEW_ROW`](#ggml_cann_kquant_few_row)).

The 950PR build also enables:

- **Fused Flash Attention** via `aclnnFusedInferAttentionScoreV5` (F16 KV,
  `-fa on` / `-fa auto`, with no mask or a mask shared across heads). Non-950PR builds use
  `aclnnFusedInferAttentionScoreV2`, which Ascend 950 rejects.
- **Fused Gated Delta Net** via `aclnnRecurrentGatedDeltaRule` /
  `aclnnChunkGatedDeltaRule` ([`GGML_CANN_FUSED_GDN`](#ggml_cann_fused_gdn),
  enabled by default).
- **1-D pooling** (`GGML_OP_POOL_1D`, `AVG` and `MAX`), **I32 `GGML_OP_CPY`**,
  **4D+ `FRACTAL_NZ` storage shapes** for `GGML_CANN_WEIGHT_NZ=on` (2-D F16
  weights), and F32 `FLOOR` / F32 `SCALE` with nonzero bias when `scale == 1`.

Recommended runtime configuration for MiniCPM-o 5 (`Q4_K_M`) on `Ascend950PR_9579`:
keep `GGML_CANN_KQUANT_CACHE_MIB=0` (default, so dense single-token decode uses
fused K-quant GEMV rather than cached F32 `MatMulV3`), keep
`GGML_CANN_KQUANT_GEMV=on` and `GGML_CANN_FUSED_GDN=on` (defaults), and set
`GGML_CANN_KQUANT_FEW_ROW=on` with `-fa 1 -b 128 -ub 128`.

Known 950PR limitations:

- `BF16` routed `MUL_MAT_ID` currently falls back to CPU (use `Q4_K_M` or
  `Q8_0` for NPU-offloaded MoE).
- CANN 9.2.2's fused `GatedDeltaRule` kernels execute in `BF16` (see
  [`GGML_CANN_FUSED_GDN`](#ggml_cann_fused_gdn)).

**310P (experimental, tested on 310P3 with CANN 9.2.2).** Substitute
`-DSOC_TYPE=Ascend310P3` and `build-310p` in the example above. The Cube path
cannot keep F32 inputs in F32. This build uses vector multiplication and reduction
for the K-quant products and contiguous F32 projections with 2-D weights, including
MoE gates. The same vector path handles contiguous F32 products with matching
batch dimensions in decomposed Gated Delta Net (up to 64 MiB of left operands).
Contiguous BF16 projection weights are expanded exactly to F32 in
tiles of up to 64 MiB. Allow another 64 MiB for products, plus the reduction
output and ACLNN workspace. This build also computes
`SSM_CONV` in F32 and supports contiguous F32 partial interleaved RoPE. These
paths prioritize precision, not throughput. This does not enable Flash Attention
or fused Gated Delta Net on 310P. Use `-fa off` for the unfused attention graph.

```sh
build-310p/bin/test-backend-ops test -b CANN0 -j 1 -o MUL_MAT_F32_GATE
build-310p/bin/test-backend-ops test -b CANN0 -j 1 -o MUL_MAT,MUL_MAT_ID -p 'singleton_gate_stride|padded_expert_blocks|projection_reduce_tail|gdn_batch_tail'
```

Keep the executables and backend libraries from the same build together. Loading a
second `libggml-cann` from another build can invalidate the registered Ascend C
kernel (`107044`), even if the CLI exits successfully.

### III. Run the inference

1. **Retrieve and prepare model**

    You can refer to the general [*Obtaining and quantizing models*](../../README.md#obtaining-and-quantizing-models) guide for model prepration.

    **Notes**:

      - K-quant support requires the optional kernels above; the default build retains its existing quantization paths.

2. **Launch inference**

    There are two device selection modes:

    - Single device: Use one device target specified by the user.
    - Multiple devices: Automatically choose the devices with the same backend.

    | Device selection | Parameter                              |
    |:----------------:|:--------------------------------------:|
    | Single device    | --split-mode none --main-gpu DEVICE_ID |
    | Multiple devices | --split-mode layer (default)           |

    Examples:

    - Use device 0:

    ```sh
    ./build/bin/llama-cli -m path_to_model -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 33 -sm none -mg 0
    ```

    - Use multiple devices:

    ```sh
    ./build/bin/llama-cli -m path_to_model -p "Building a website can be done in 10 simple steps:" -n 400 -e -ngl 33 -sm layer
    ```

#### MiniCPM-V 4.7 on a single Ascend device

Build [MiniCPM-V 4.7](../multimodal/minicpmv4.7.md) with the [optional K-quant kernels](#optional-k-quant-kernels).
For an Ascend 310P3, use `-DSOC_TYPE=Ascend310P3` and replace `build-a3` with
`build-310p` below. The 16× `mmproj-model-f16.gguf` includes BF16 projection
weights. On 310P, check `reserve_compute_meta: graph splits = 1` as well as
`CLIP using CANN0 backend`: selecting the device alone does not rule out CPU fallback.

For the 35B-A3B Q4_K_M model, select the same logical device for the decoder and vision encoder:

```sh
cmake --build build-a3 --target llama-mtmd-cli
MTMD_BACKEND_DEVICE=CANN0 GGML_CANN_WEIGHT_NZ=off GGML_CANN_OPERATOR_FUSION=off \
    build-a3/bin/llama-mtmd-cli -m "$MODEL" --mmproj "$MMPROJ" \
    -dev CANN0 -ngl 99 -ot '^token_embd[.]weight$=CANN0' --no-repack -fit off -fa off \
    -c 4096 -b 128 -ub 32 -t 4 --jinja --temp 0 --image "$IMAGE" -p 'What is in the image?' -lv 4
```

Check for `CLIP using CANN0 backend` in addition to decoder layer offload. To isolate
the vision backend, repeat with `--no-mmproj-offload`. If `test-mtmd-canvas` is available, build it separately
for a CPU preprocessing check and run `build-a3/bin/test-mtmd-canvas "$MODEL" "$MMPROJ" 16`
(use `4` with the 4× projector).

### **GitHub contribution**:
Please add the **[CANN]** prefix/tag in issues/PRs titles to help the CANN-team check/address them without delay.

## Updates
### Basic Flash Attention Support
The basic FA kernel with aclnnops has been added in aclnn_ops.cpp.
Currently, the FA only supports the cases with FP16 KV tensors and NO logit softcap.
Since the aclnn interface for flash attention cannot support the logit softcap, we will only update the quantized version in the future.

Authors from Peking University: Bizhao Shi (bshi@pku.edu.cn), Yuxin Yang (yxyang@pku.edu.cn), Ruiyang Ma (ruiyang@stu.pku.edu.cn), and Guojie Luo (gluo@pku.edu.cn).

We would like to thank Tuo Dai, Shanni Li, and all of the project maintainers from Huawei Technologies Co., Ltd for their help during the code development and pull request.

## Environment variable setup

### GGML_CANN_MEM_POOL

Specifies the memory pool management strategy, Default is vmm.

- vmm: Utilizes a virtual memory manager pool. If hardware support for VMM is unavailable, falls back to the legacy (leg) memory pool.

- prio: Employs a priority queue-based memory pool management.

- leg: Uses a fixed-size buffer pool.

### GGML_CANN_DISABLE_BUF_POOL_CLEAN

Controls automatic cleanup of the memory pool. This option is only effective when using the prio or leg memory pool strategies.

### GGML_CANN_WEIGHT_NZ

Converting the matmul weight format from ND to NZ to improve performance. Enabled by default.

### GGML_CANN_KQUANT_CACHE_MIB

Optional F32 weight cache for `GGML_CANN_KQUANTS=ON` in eager mode. Set this
before starting the process, e.g. `GGML_CANN_KQUANT_CACHE_MIB=4096` for up to
4 GiB per logical device. The limit is shared by all models and contexts on
that device in the process. The default is `0` (disabled). Invalid or overflowing
unsigned decimal MiB values disable the cache with a warning.

Only contiguous, non-view, read-only 2-D K-quant weights used by `MUL_MAT`
are eligible. The first use unpacks the whole matrix in the usual chunks;
later uses share it across contexts. This trades extra memory and first-use
latency for less repeated unpacking. The original GGUF weights remain resident.
`GET_ROWS` and routed `MUL_MAT_ID` do not use this cache.

Size the limit to leave room for KV, workspace and other models. Each allocation
also checks for at least 2 GiB of remaining free HBM at that instant. If a matrix
does not fit or device allocation runs out of memory, it uses the original
chunked unpack path on the device. There is no eviction.

Use synchronous uploads for weights. Asynchronous writes or graph outputs
disqualify their buffer. A write through GGML after a fill drains readers,
releases the entire buffer's cache and disables it until the buffer is recreated.
Do not mutate cached weights through raw device pointers. The first reader on
another stream may wait for the fill; ordinary hits do not synchronize the device.

With tests enabled, build `test-cann-kquant-cache`
and run `ctest --test-dir <build> -R '^test-cann-kquant-cache-' --output-on-failure`
on an idle device. The test uses two backends on device 0 and synthetic weights.

### GGML_CANN_KQUANT_GEMV

**Enabled by default on Ascend 950PR (`on`).** Set `GGML_CANN_KQUANT_GEMV=off`
before creating a backend to fall back to unpacked F32 `Mm` / `BatchMatMul` for
single-token K-quant projections. Requires `GGML_CANN_KQUANTS=ON` on
`Ascend950PR_95xx`.

Fuses `Q3_K`, `Q4_K` and `Q6_K` dequantization with F32 dot-product
accumulation directly in vector registers for:

- **Single-token dense `MUL_MAT`** (`x->ne[1] == 1`, `K % 256 == 0`, `K <= 8192`)
  when no `GGML_CANN_KQUANT_CACHE_MIB` F32 weight cache is active on that buffer.
  Prefer leaving `GGML_CANN_KQUANT_CACHE_MIB=0` on 950PR so decode reads packed
  quantized weights instead of 4× larger cached F32 matrices.
- **Single-token routed `MUL_MAT_ID`** (`ids->ne[1] == 1`) for **any `top_k`**
  (including variable/pruned `top_k < 8`), supporting both broadcast (gate/up)
  and per-slot (down) activations while emitting `NaN` for out-of-range expert
  IDs without reading weights.

### GGML_CANN_FUSED_GDN

**Enabled by default on Ascend 950PR (`on`).** Controls fused
`GGML_OP_GATED_DELTA_NET` execution via `aclnnRecurrentGatedDeltaRule` (`T = 1`)
and `aclnnChunkGatedDeltaRule` (`T > 1`) on `Ascend950PR`.

CANN 9.2.2's `GatedDeltaRule` kernels only accept `BF16` inputs/state (`F32` is
rejected by the operator), so inputs and recurrent state are cast to `BF16`
internally and outputs are cast back to `F32`. In a 128-token MiniCPM-o 5
greedy decode test, the generated tokens matched the decomposed `F32` path.
Synthetic `test-backend-ops -b CANN0 -o GATED_DELTA_NET`
cases exhibit BF16 NMSE (~`1e-5`) above the test suite's strict F32 `1e-7`
threshold. Set `GGML_CANN_FUSED_GDN=off` for the decomposed F32 path. This
disables the fused operator, so backend tests skip it rather than validate it.

### GGML_CANN_KQUANT_FEW_ROW

Experimental, **off by default**. Set `GGML_CANN_KQUANT_FEW_ROW=on` before
creating a backend to accelerate grouped routed `MUL_MAT_ID` prefill on
`Ascend950PR_9579`. Requires `GGML_CANN_KQUANTS=ON` (works in both eager and
ACL Graph modes on 950PR). The kernels keep the original GGUF layout and F32
activations and work independently of the F32 weight cache.

Each eligible operation selects 8 of 256 experts and uses either a broadcast
2048 → 512 projection or a per-slot 512 → 2048 projection. The I32 routing
table must be 32-byte aligned with a row stride of 8 or 256 elements. `Q3_K`,
`Q4_K` and `Q6_K` all use register-based SIMD unpacking.

- **1 token:** handled by fused GEMV when `GGML_CANN_KQUANT_GEMV=on`; when
  `GGML_CANN_KQUANT_GEMV=off`, unpacks the selected experts directly while
  keeping the original matmul shapes (no grouping or routing scratch needed).
- **8–128 tokens:** group up to eight rows per expert and use batched matmul.
  At 128 tokens the backend reserves at most 352 groups for 1,024 selections.
  Empty groups skip unpacking, but matmul still computes padded rows, so
  workloads with little expert reuse may be slower.
- **Other token counts, Top-K values or supported layouts:** keep the original
  per-token path (or fused GEMV for `T = 1`). Eligibility is checked per
  operation, including when the model varies Top-K by layer or phase. Changing
  the matmul shape can affect rounding, notably for Top-6 and Top-7.

Use `-b 128 -ub 128` to allow a full 128-token microbatch. When comparing
outputs with the option off and on, keep the microbatch size fixed: changing
it can change floating-point results even with the option off.

The first grouped operation on each backend allocates about 27.52 MiB of
scratch outside the weight cache budget, in addition to the normal temporary
weights and ACLNN workspace. If this allocation would leave less than 2 GiB
of free HBM or fails for lack of resources, the backend disables both fast
paths until recreated.

With tests enabled, compare both paths on an idle
device 0 with at least 3 GiB free. Check that the test runs rather than skips:

```sh
cmake --build build-950pr --target test-cann-kquant-few-row
ctest --test-dir build-950pr -R '^test-cann-kquant-few-row$' --output-on-failure
```

### GGML_CANN_ACL_GRAPH

Operators are executed using ACL graph execution, rather than in op-by-op (eager) mode. Enabled by default. This option is only effective if `USE_ACL_GRAPH` was enabled at compilation time. To enable it, recompile using:

```sh
cmake -B build -DGGML_CANN=on -DCMAKE_BUILD_TYPE=release -DUSE_ACL_GRAPH=ON
cmake --build build --config release
```

### GGML_CANN_GRAPH_CACHE_CAPACITY

Maximum number of compiled CANN graphs kept in the LRU cache, default is 12. When the number of cached graphs exceeds this capacity, the least recently used graph will be evicted.

### GGML_CANN_PREFILL_USE_GRAPH

Enable ACL graph execution during the prefill stage, default is false. This option is only effective when FA is enabled.

### GGML_CANN_OPERATOR_FUSION

Enable operator fusion during computation, default is false. This option fuses compatible operators (e.g., ADD + RMS_NORM) to reduce overhead and improve performance.
