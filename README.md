# hy4-flash-v100

1Cat-vLLM engine for serving [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) on four V100-SXM2-32GB
GPUs, with the `fast15` launch profile. It runs our
[Hy4-flash-W4A16-AWQ](https://huggingface.co/philbert440/Hy4-flash-W4A16-AWQ) checkpoint, which ships the shared
expert's int8 packs inside the checkpoint, as well as any checkpoint using the same AWQ-g32 layout with a separate
shared-expert cache. One request decodes at 107.3 tok/s plain and 157.2 tok/s with the built-in DFly2 drafter on 96
real prompts, a 32K prompt reaches its first token in 8.07 s, and DCP=2 serves the full 1M-token (1,048,576) window
with 5/5 needle retrieval.

- Recipe: [HY4-V100.md](HY4-V100.md)
- Prebuilt SM70 wheel and shared-expert cache tools:
  [release `hy4-fast15-20261129`](https://github.com/philbert440/hy4-flash-v100/releases/tag/hy4-fast15-20261129)
- Model page with measurements: https://philtompkins.com/models/hy4-flash
- Upstream engine: https://github.com/1CatAI/1Cat-vLLM

## Exact base

| | |
|---|---|
| Upstream | 1Cat-vLLM `main` @ [`1fa9c438bc6e593dbfdd9430b23012a82023bed8`](https://github.com/1CatAI/1Cat-vLLM/commit/1fa9c438bc6e593dbfdd9430b23012a82023bed8) (2026-11-19) |
| Hy4-flash support | Leonccaa's port from [ReVolta](https://github.com/Leonccaa/ReVolta) `v0.2.0rc13`, 47 commits applied as one |
| This engine | the `fast14` speed work, shared-expert cache & sidecar loader, `fast15` prefill/DFly2/DCP work, `hy_v4` `tool_choice` enforcement, startup optimizations, and DFly2 decode host/kernel work |
| Tags | `hy4-fast14-20261124`, `hy4-fast14-20261124b`, `hy4-fast14-20261125`, `hy4-fast15-20261128`, `hy4-fast15-20261129` |

The history builds cleanly from the upstream base:

1. upstream `main`, unmodified, without upstream history;
2. the ReVolta port, authored by Leonccaa (its message lists the 47 ReVolta commit ids);
3. the `fast14` engine and `tools/hy4/shared_w8_cache.py`;
4. `rebind` support and release recipe (`hy4-fast14-20261124b`);
5. the sidecar loader (`HY4_W8_SHARED_SIDECAR=1`), `tools/hy4/qpack_shared_sidecar.py`, and `tools/hy4/engram_reencode.py` (`hy4-fast14-20261125`);
6. the `fast15` profile: faster prefill, DFly2 verification with the hyper-connection bridge, and fused context-parallel merges (`hy4-fast15-20261128`);
7. `hy4-fast15-20261129`:
   - `hy_v4` tool parser enforcement of `tool_choice="required"` and named function `tool_choice` via `StructuralTag` grammar;
   - faster SM70 startup (mmap AWQ weight load, batched `awq_sm70_compact_prep_batched` GPU prep, transparent hugepage Engram pinning) plus +9.7K–19.4K extra KV cache tokens;
   - DFly2 decode host-gap & kernel optimization (coalesced `m=1` W8 LM head, GPU-side confidence early-exit in a single `all_tokens_graph`, fused `dfly_stage_c1_inputs` and `hy4_reconcile_tails` CUDA kernels, TP-local greedy DFly2 verification, and C1 worker prep fast paths): 149.2 → 157.2 tok/s on 96 real prompts with identical 1.659 acceptance.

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
