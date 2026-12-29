# Serving layouts and benchmarks

Every preset (`configs/models/<key>.yaml`) uses the layout that measured fastest per GPU on one
8xH100 node, 1024 input / 1024 output tokens, 256 concurrent requests per GPU,
`vllm bench serve --ignore-eos`, BF16 KV cache. Measurements are from 2026-09-27.

| key | layout on 8 GPUs | out tok/s per GPU | measured as |
|---|---|---:|---|
| `qwen3-8b` | 1 server, TP1 x DP8 | 6,616 | whole node: 52.9k |
| `qwen3-14b` | 1 server, TP2 x DP4 | 4,351 | one TP2 replica (TP1: 4,262) |
| `qwen3-32b` | 1 server, TP2 x DP4 | 1,952 | one TP2 replica (TP4: 1,845) |
| `qwen3.5-9b` | 1 server, TP1 x DP8 | 8,756 | one GPU (TP2: 7,965) |
| `qwen3.5-35b-a3b` | 4 servers, TP2 each | 6,248 | whole node: 50.0k |
| `gemma4-26b-a4b-it` | 4 servers, TP2 each | 4,597 | whole node: 36.8k |
| `gemma4-31b-it` | 1 server, TP4 x DP2 | 1,294 | whole node: 10.4k |
| `olmo3-32b-think-dpo` | 1 server, TP2 x DP4 | 1,747 | one TP2 replica (TP4: 1,699) |
| `olmo3-1125-32b` | 1 server, TP2 x DP4 | 1,739 | one TP2 replica (TP4: 1,663) |
| `olmo3-1025-7b` | 1 server, TP1 x DP8 | 2,512 | one GPU (TP2: 2,398) |
| `olmo2-1124-13b` | 1 server, TP2 x DP4 | 1,450 | one TP2 replica (TP1: 1,296) |
| `olmo2-1124-7b` | 1 server, TP1 x DP8 | 2,621 | one GPU (TP2: 2,507) |
| `deepseek-r1-distill-llama-8b` | 1 server, TP1 x DP8 | 7,422 | one GPU |
| `deepseek-v4-flash` | 1 server, DP8 attention + EP8 | 2,877 | whole node: 23.0k at 4096 in flight |
| `glm-5.3-flash` | 1 server, TP2 x DP4 attention + EP8 | 1,072 | whole node: 8.6k at 1024 in flight |

"One replica" rows are per-GPU numbers from one server of the preset's size. Dense models'
in-server DP measured linear (Qwen3-8B: 6,679 tok/s on 1 GPU, 6,616 per GPU on 8), so those
numbers carry over to the whole node.

The four OLMo base models (`olmo3-1125-32b`, `olmo3-1025-7b`, `olmo2-1124-13b`, `olmo2-1124-7b`,
measured 2026-09-30) ship no chat template. Their presets pass one that joins the messages as raw
text, so `chat`/`batch` return a plain continuation of the prompt (no reasoning, and generation
often runs to `--max-tokens`). The 7B/13B models have no GQA (32/40 KV heads), so they are
KV-cache bound: 2.5k tok/s per GPU vs Qwen3-8B's 6.6k. OLMo 2 has a 4,096-token context.

Any other HF repo id or local path works with vLLM defaults: `inference serve org/model --num-gpus 2`.

## Why these layouts

- **Dense models: one server, vLLM data parallel.** `--num-gpus 8` with TP=1 gives 8 DP ranks
  behind one endpoint, and they scale linearly (Qwen3-8B: 6,679 tok/s on 1 GPU, 52,931 on 8).
- **Small MoE models: independent servers.** vLLM's in-server DP runs MoE layers in lockstep
  across DP ranks. Qwen3.5-35B-A3B as TP2 x DP4 in one server gave 3,237 tok/s per GPU; as one
  DP8 + EP8 server 5,203; as 4 separate TP2 servers 6,248 (Gemma 4 26B-A4B: 3,232 / 4,462 /
  4,597). Presets with `data_parallel_size` split the GPUs into separate servers on consecutive
  ports (`--port`, `--port`+1, ...). `inference batch` finds them and round-robins requests.
- **Node-sized MoE models with MLA (DSV4-Flash, GLM-5.3-Flash): DP attention + EP.** They only
  fit on the whole node, and with TP the MLA latent KV is replicated on every rank. DSV4 with
  DP8+EP8 gave 23.0k tok/s vs 9.2k at TP8+EP (2.5x). GLM needs TP2 x DP4 (8.6k vs 6.3k at TP8):
  pure DP8 leaves too little memory for its KDA state (3.4k).
- **Attention / kernels.** vLLM 0.30 auto-selection was best or tied everywhere measured:
  FA3 for dense Qwen/Llama/OLMo (FlashInfer 1.5% slower), FA4 for Gemma 4 (Triton within 2%;
  FlashInfer rejects Gemma 4's bidirectional multimodal attention), FlashInfer GDN prefill for
  Qwen3.5 (FLA Triton and CuTe-DSL within 1%; decode uses FLA's recurrent kernels).
  `--performance-mode throughput` changed nothing (+0.3%) and OOMs Gemma 4.
- **Concurrency.** `inference batch` keeps `batch_concurrency` requests in flight (default 256
  per GPU, 4096 for DSV4). The server runs at most `max_num_seqs` per rank and queues the rest.

## Opt-in: FP8 KV cache

`--vllm-arg=--kv-cache-dtype=fp8` gives more concurrent sequences on KV-bound models: Qwen3-14B
+48% (4,262 -> 6,291), Qwen3-8B +29% (6,679 -> 8,594 at 512 concurrent). It is not a default.
On the full GSM8K test set (Qwen3-8B, thinking, greedy) accuracy went 95.38% -> 94.69%
(20 vs 11 discordant questions, McNemar p=0.15), and generations hit the 12k-token limit
3x as often (4 -> 12). Check it on your own task before using it.

## Reading these numbers

- One workload shape (1,024 tokens in, 1,024 out, 256 concurrent requests per GPU). Short prompts,
  long contexts or low concurrency can favour another layout.
- Layouts were compared by throughput. Latency was not optimized.
- Rows marked "one replica" or "one GPU" were not measured on all eight GPUs.
