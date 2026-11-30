# hy4-flash-v100

1Cat-vLLM engine for serving [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) (155.5B MoE, 12B active, 1M context, built-in DFly2 drafter, multi-image + video vision tower) on four **Tesla V100-SXM2-32GB** GPUs with the `fast15` SM70 profile.

- **Prebuilt SM70 wheel & assets:** [release `hy4-fast15-20261130`](https://github.com/philbert440/hy4-flash-v100/releases/tag/hy4-fast15-20261130)
- **Default 4-bit weights (with built-in shared-expert sidecar):** [`philbert440/Hy4-flash-W4A16-AWQ`](https://huggingface.co/philbert440/Hy4-flash-W4A16-AWQ) (0.0407 nats KL to BF16)
- **Full recipe & tuning guide:** [HY4-V100.md](HY4-V100.md)
- **Model page & benchmarks:** https://philtompkins.com/models/hy4-flash

**Measured on 4× V100-SXM2-32GB (NVLink, 300 W):**
- **Decode:** 113–114 tok/s plain C1 (589.8 tok/s C16) · **166–171 tok/s** real DFly2 C1 / 303.8 random C1 (**607.8 tok/s** DFly2 C4)
- **Prefill (fused SM70 DSA V3c, `B=8192`, `NCCL_PROTO=Simple`):** **5,191 tok/s** (~15K) · **4,851 tok/s** (~61K) · **4,624 tok/s** (~123K)
- **Multimodal (multi-image + video):** full interleaved 3D MRoPE fused decode (`HY4_F7_ATTN_PREP` + `VLLM_HY4_POSITION_FUSION` active — zero decode regression), auto-downscaling for high-res screenshots, chunked ViT for V100 VRAM safety (~399K KV tokens free at 262K max len)
- **1M context (`DCP=2`):** 1,048,576 tokens in **309 s** prefill (`3,391 tok/s`), 5/5 needles, 76–90 tok/s plain decode (144–260 tok/s with DFly2 at 128K–512K)

---

## Quick Start (4× V100-32GB)

**Prerequisites:** 4× V100 32GB (NVLink recommended), ~60 GiB host RAM (pinned Engram tables), 168.5 GB disk, CUDA 12.8 toolkit (`nvcc`), `gcc-14`/`g++-14`, Python 3.12, `uv`, and `huggingface-hub` (`hf`).

### 1. Download the quantized weights

```bash
hf download philbert440/Hy4-flash-W4A16-AWQ --local-dir Hy4-flash-W4A16-AWQ
(cd Hy4-flash-W4A16-AWQ && sha256sum -c SHA256SUMS)
```

`philbert440/Hy4-flash-W4A16-AWQ` ships `hy4-v100-shared-w8.safetensors` inside the checkpoint directory, so no separate cache download or `rebind` step is needed.

### 2. Install the prebuilt SM70 wheel

```bash
TAG=hy4-fast15-20261130
WHEEL=1cat_vllm-1.5.4.dev157+hy4fast15.20261130-cp312-cp312-linux_x86_64.whl
gh release download "$TAG" -R philbert440/hy4-flash-v100 -p "$WHEEL" -p SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "./$WHEEL" ninja --torch-backend=cu128
```

*(No `gh` CLI? Download the wheel and `SHA256SUMS` directly from the [`hy4-fast15-20261130` release page](https://github.com/philbert440/hy4-flash-v100/releases/tag/hy4-fast15-20261130). To build from source instead, see [HY4-V100.md §3](HY4-V100.md#3-install-the-engine).)*

### 3. Launch the server (DFly2 + Vision/Video + Fused Prefill)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3   # one NVLink quad
export VLLM_HY4_PROFILE=fast15
export HY4_W8_SHARED_SIDECAR=1
export VLLM_HY4_DFLY_GRAPHS=both
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_SM70_QUANT_BACKEND=turbomind VLLM_USE_BREAKABLE_CUDAGRAPH=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_PROTO=Simple
export CUDA_HOME=/usr/local/cuda-12.8 NVCC_CCBIN=g++-14

# Optional: prefix with `numactl --cpunodebind=<node> --preferred=<node>` for your GPUs' NUMA node
.venv/bin/vllm serve Hy4-flash-W4A16-AWQ --served-model-name hy4-flash \
  --hf-overrides '{"architectures":["HYV4FlashVLForConditionalGeneration"]}' \
  --limit-mm-per-prompt '{"image":8,"video":1}' \
  --tensor-parallel-size 4 --decode-context-parallel-size 1 \
  --dtype half --kv-cache-dtype fp8_ds_mla \
  --max-model-len 262144 --max-num-batched-tokens 8192 --max-num-seqs 8 \
  --gpu-memory-utilization 0.97 \
  --enable-chunked-prefill --no-disable-hybrid-kv-cache-manager --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --reasoning-parser hy_v4 --enable-auto-tool-choice --tool-call-parser hy_v4 \
  --speculative-config '{"num_speculative_tokens":5,"method":"dfly"}' \
  --compilation-config '{"mode":0}' --no-async-scheduling
```

- **Text-only (more KV cache):** drop `--hf-overrides` and `--limit-mm-per-prompt` (~453K KV tokens at `B=8192`, or ~557K at `B=4096`).
- **Full 1M context (1,048,576 tokens):** drop `--hf-overrides`/`--limit-mm-per-prompt`, set `--decode-context-parallel-size 2 --max-model-len 1048576 --max-num-batched-tokens 4096 --max-num-seqs 2` (`1,113,862` KV tokens with DFly2; `1,223,988` plain).
- **Plain decode / high concurrency:** drop `--speculative-config` and `--no-async-scheduling`, set `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` and `--max-num-seqs 16`.
- **Thinking toggle:** thinking is on by default; pass `"chat_template_kwargs": {"reasoning_effort": "no_think"}` (or `"none"`) per request to disable it.

### 4. Smoke test

```bash
curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy4-flash",
  "max_tokens": 64,
  "messages": [{"role": "user", "content": "Name the capital of France."}],
  "chat_template_kwargs": {"reasoning_effort": "no_think"}
}'
```

For full tuning details, building from source, using checkpoints without a sidecar (`leoncca/Hy4-flash-AWQ-g32`), and complete benchmark tables, see **[HY4-V100.md](HY4-V100.md)**.

---

## Exact base & release history

| | |
|---|---|
| Upstream | 1Cat-vLLM `main` @ [`1fa9c438bc6e593dbfdd9430b23012a82023bed8`](https://github.com/1CatAI/1Cat-vLLM/commit/1fa9c438bc6e593dbfdd9430b23012a82023bed8) (2026-11-19) |
| Hy4-flash support | Leonccaa's port from [ReVolta](https://github.com/Leonccaa/ReVolta) `v0.2.0rc13`, 47 commits applied as one |
| This engine | `fast14`/`fast15` SM70 kernels, shared-expert cache & sidecar loader, `hy_v4` `tool_choice` enforcement, `DCP=2` NVLink P2P 1M context, fused DSA V3c prefill, and multi-image/video multimodal with 3D MRoPE fused decode |
| Tags | `hy4-fast14-20261124` .. `hy4-fast14-20261125`, `hy4-fast15-20261128`, `hy4-fast15-20261129` .. `hy4-fast15-20261129.7`, **`hy4-fast15-20261130`** |

The history builds cleanly from the upstream base:

1. upstream `main`, unmodified, without upstream history;
2. the ReVolta port, authored by Leonccaa (its message lists the 47 ReVolta commit ids);
3. the `fast14` engine and `tools/hy4/shared_w8_cache.py`;
4. `rebind` support and release recipe (`hy4-fast14-20261124b`);
5. the sidecar loader (`HY4_W8_SHARED_SIDECAR=1`), `tools/hy4/qpack_shared_sidecar.py`, and `tools/hy4/engram_reencode.py` (`hy4-fast14-20261125`);
6. the `fast15` profile: faster prefill, DFly2 verification with the hyper-connection bridge, and fused context-parallel merges (`hy4-fast15-20261128`);
7. `hy4-fast15-20261129`: `hy_v4` `tool_choice` grammar enforcement (`required` & named function), faster SM70 startup (mmap AWQ + batched GPU prep + THP Engram pinning), and DFly2 decode host-gap & kernel optimizations (149.2 → 157.2 tok/s on 96 real prompts);
8. `hy4-fast15-20261129.1`: consolidated `hy4_moe_entry`, fused W8 split-K + TP4 push RMSNorm (`boundary_ar_finish_norm`), and fused FP8-MLA cache writes inside `hy4_prep_norms` (107.3 → 111.1 tok/s plain, 157.2 → 167.7 tok/s DFly2);
9. `hy4-fast15-20261129.2`: plain C1 greedy LM head fastpath (`w8_head_tile_max_m1` ~91% HBM2), non-cooperative `attn_merge_v_gate`, zero-spin `hy4_bridge_fused_rms_32`, and SWA verify slot caching (111.1 → 113.7 tok/s plain, 167.7 → 171.3 tok/s DFly2);
10. `hy4-fast15-20261129.3`: bit-exact 32-column `hy4_prep_uk_wide32` (113.7 → 114.0 tok/s plain, 171.3 tok/s DFly2);
11. `hy4-fast15-20261129.4`: TurboMind AWQ MoE prefill tiles, expanded DSA union, SMEM HC stage-1, and large-M Engram AllGather (8K TTFT 1.93 → 1.64 s / up to 5,015 tok/s, 32K TTFT 8.07 → 7.54 s);
12. `hy4-fast15-20261129.5`: multi-stream concurrency `RB=1..3` / `m <= 24` fused W8/AR/HC/MoE kernels and batched DFly2 GPU staging (**DFly2 C4 607.8 tok/s**, **C2 446.6 tok/s**, **Plain C4 323.8 tok/s**);
13. `hy4-fast15-20261129.6`: 16-row HMMA prefill indexer, split-CTA top-512, H16 `DCP=2` paged prefill, and FP16 A2A (1M prefill 392.3 → 311.1 s, 1M decode 55.7 → 73.2 tok/s, 5/5 needles);
14. `hy4-fast15-20261129.7`: direct 2-GPU NVLink P2P IPC for `DCP=2` (`0.523 ms/step`, **90.4 / 89.2 / 85.4 / 76.3 tok/s** plain across 128K–1M, **309.2 s** 1M prefill, `DCP=2` + DFly2 fits full 1M in 1.11M KV), `m <= 64` high-concurrency paths (**Plain C16 589.8 tok/s**, **DFly2 C8 418.2 tok/s**), and 4 native `STACK:0` CUDA Engram kernels (zero Engram Triton cold JIT);
15. **`hy4-fast15-20261130`**:
    - **Fused SM70 DSA prefill kernel V3c (`hy4_dsa_flash_union_kernel`)**: `BM=32, BN=32` Volta HMMA FlashAttention with `bit2↔bit4` SMEM bank-conflict swizzle (`90.5 TFLOP/s` pure SMEM HMMA, `STACK:0`/`LOCAL:0`), lazy once-per-layer FP16 `k_all` pre-unpack, `CUBLAS_GEMM_ALGO10_TENSOR_OP` PV fix for `u_pad > 8192`, and 3-regime adaptive dispatch (`u <= 7200` cuBLAS / `7200 < u <= 14500` Flash V3 / `u > 14500` paged prefill). Combined with `NCCL_PROTO=Simple` and `--max-num-batched-tokens 8192`, cold prefill reaches **5,191 tok/s** (~15K), **4,851 tok/s** (~61K), and **4,624 tok/s** (~123K) (+8–15% over `.7` baseline).
    - **Full multimodal support (multi-image + video) with zero decode slowdown**: extended `rope_phases_sm70` (`hy4_attn_prep_sm70.cu`) with an exact interleaved 3D MRoPE CUDA kernel (`hy4_mrope_phases_kernel`) so `HY4_F7_ATTN_PREP` and `VLLM_HY4_POSITION_FUSION` stay active under `HYV4FlashVLForConditionalGeneration` (**166–171 tok/s** C1 DFly2 decode preserved); lifted the single-image/no-video/raw-pixel caps (`process_pil` auto-downscales high-res screenshots to `<= 1024×1024`, exact Tencent `smart_resize_video` + `process_video`, patch-chunked ViT encoder capping FP32 activation peak on V100, and HF Hub `config.json` loading in `load_vision_config`).
    - **Safe reasoning parser update**: accepts `"none"` alongside `"no_think"` in `HYV4ReasoningParser` and honors `enable_thinking: false` only when the active chat template explicitly supports it (or `HY4_RESPECT_ENABLE_THINKING=1` is set).

Every speed path sits behind its own environment switch. `VLLM_HY4_PROFILE=reference` turns them all off and
`VLLM_HY4_PROFILE=fast15` turns on the measured set (`fast14` remains available). See `vllm/models/hy_v4_flash/profile.py`.

## Licences and credits

- Engine code: Apache-2.0, from [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) and vLLM. The upstream README is in
  [README.1Cat-vLLM.md](README.1Cat-vLLM.md).
- Hy4-flash support: Leonccaa's [ReVolta](https://github.com/Leonccaa/ReVolta), Apache-2.0. See `NOTICE` and
  `OVERLAY-LEDGER.md`.
- Model: Hy4-flash by the Tencent Hy Team, under the
  [Tencent Hy License, Version 1.0](https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE). The quantized
  weights this engine serves are derivatives under the same licence; our checkpoint keeps the AWQ-g32 layout and
  non-expert files established by leoncca's checkpoint. This repo contains no weights. The release's shared-expert
  cache is quantized from those weights, so it is also under the Tencent Hy License; the release includes the licence
  text and a NOTICE.
