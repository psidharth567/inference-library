# Serving

## Layout and resolution

- Weights: explicit path > `$INFERENCE_MODELS_DIR/<key>` > `models/<key>` (a gitignored symlink
  farm, e.g. `models/qwen3-8b -> /shared/models/Qwen3-8B`) > `$HF_HOME` cache > download by repo
  id into `$HF_HOME` (default `.cache/huggingface`).
- Local model dirs are bind-mounted read-only at the same path (HF snapshots: the whole
  `models--org--name` dir, since snapshot files link into `../../blobs`).
- Logs: `logs/<container>.log`. Container names: `inference-<key>-<port>`.
- Per-server compile/JIT caches: `/tmp/inference-lib-<uid>/<container>` on the node
  (`$INFERENCE_CACHE_DIR`). The first start of a model on a node compiles kernels; later starts reuse them.

## Host constraints handled by the launcher

These notes explain launcher choices that look odd.

- **CUDA 13 on older drivers.** The image ships CUDA 13, which needs driver 580 or newer. On older
  datacenter drivers the launcher puts `/usr/local/cuda/compat` first on `LD_LIBRARY_PATH`. NVIDIA
  doesn't support this on GeForce cards, so those need driver 580 or newer. The `v0.30.0-cu129` image tag is
  not usable here: it still contains a CUDA 13 torch and fails with "driver too old".
- **No `--ipc=host`.** Containers run as your uid, so no root-owned files land on shared storage.
  With host IPC, systemd-logind's RemoveIPC deletes that uid's semaphores in /dev/shm whenever
  one of its ssh sessions closes, which kills multi-GPU startup (`SemLock ... FileNotFoundError`).
  Containers get a private `--shm-size 64g` instead.
- **Containers get an `/etc/passwd` entry for your uid** (the image's file plus one line). Older
  vLLM/torch call `getpwuid()` and crash without one.
- **Caches are node-local and per server.** When servers shared one cache on network storage,
  concurrent starts produced corrupt Inductor entries ("CUDA driver error: file not found")
  and missing FlashInfer cubins (`Assertion failed: !cubin.empty()`).
- **GLM-5.3-Flash / DSV4-Flash set `VLLM_ALLREDUCE_USE_FLASHINFER=0`.** With FlashInfer's
  one-shot all-reduce (mnnvl or trtllm), TP=8 startup hangs in CUDA-graph capture: rank 0
  blocks in a lazy kernel load while its GPU spins in the all-reduce. `CUDA_MODULE_LOADING=EAGER`
  also avoids the hang, but it stalls CUDA init for 10+ minutes.
- **GLM-5.3-Flash uses `--moe-backend deep_gemm`.** The auto-picked FLASHINFER_CUTLASS FP8 MoE
  crashed at the first MoE call (missing cubin). That happened while caches were still shared,
  so it may have been the cache race above. DeepGEMM is the configuration that was measured.
- **DeepSeek-R1-Distill-Llama-8B** declares `LlamaTokenizerFast` but ships a byte-level BPE
  `tokenizer.json`. transformers 5 rebuilds it as SentencePiece, so both encode and decode
  are wrong. The preset's `tokenizer_class: PreTrainedTokenizerFast` serves a patched copy of
  the tokenizer config. No other preset is affected (checked encode/decode round trips for all).
