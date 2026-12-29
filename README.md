# inference-library

Serve open models with vLLM and run large batch jobs from the command line, with settings for 21
models.

- **One command to serve.** `inference serve qwen3-8b` picks free GPUs, starts a pinned vLLM container
  and exposes an OpenAI-compatible API.
- **Batch jobs that finish.** Results are saved row by row. A crashed server is restarted, and running
  the same command again resumes the job.
- **Valid outputs.** JSON schemas and your own checks are applied to every answer, and bad answers are
  sent back to the model with the reason.
- **Fast by default.** Each preset uses the GPU layout that measured fastest for that model.

## Requirements

| To do this | You need |
|---|---|
| Serve models | Linux, NVIDIA GPUs, Docker with the NVIDIA Container Toolkit |
| Run batch jobs against an existing server | Python 3.10 to 3.13 |

The presets are tuned for 8x H100 80 GB. For fewer GPUs, add `--num-gpus 1` (or 2, 4): the layout is
adjusted for you. The model still has to fit in GPU memory, so on one GPU start with a 7B to 14B model.
DeepSeek-V4-Flash and GLM-5.3-Flash need all 8.

On a consumer GPU, start with `qwen3-0.6b`, `qwen3-1.7b` or `llama-3.2-1b-instruct`, and lower
`--max-model-len` if memory runs out. GeForce cards need driver 580 or newer.

## Install

```bash
git clone https://github.com/psidharth567/inference-library && cd inference-library
bash scripts/setup_env.sh           # needs uv; installs the client only, no PyTorch or vLLM
export PATH=$PWD/.venv/bin:$PATH
```

## Quick start

```bash
inference list                                      # available presets
inference serve qwen3-8b --num-gpus 1 --detach      # pulls the image and model on first use
inference chat -m qwen3-8b -p "Explain LoRA in two sentences"
inference stop
```

Any Hugging Face model works too: `inference serve org/model --num-gpus 2`.

## Batch jobs

Put your prompts in a JSONL, JSON, CSV, TSV, TXT, YAML or Parquet file:

```json
{"prompt": "Summarize: ..."}
{"prompt": "Translate to French: ...", "system": "You are a translator."}
```

```bash
inference batch -m qwen3-8b -i prompts.jsonl -o out.jsonl --max-tokens 1024
```

This starts a server if none is running and stops it afterwards. Every output row keeps your input
columns and adds `responses`, `reasoning`, `finish_reason`, token counts and `error`.

| To do this | Add |
|---|---|
| Force JSON that matches a schema | `--json-schema schema.json` |
| Check answers with your own function | `--validator checks.py:is_valid` |
| Get several samples per prompt | `--n 4 --seed 1` |
| Turn thinking off | `--thinking off` |
| Use a server that is already running | `--base-url http://host:8000/v1` |
| Spread the job over several machines | `--nodes host1,host2` (needs shared storage) |
| Check the input without running | `--dry-run` |

From Python:

```python
from inference_lib import SamplingParams, get_client, run_batch, serve

with serve("qwen3-8b", num_gpus=1) as server:
    rows = run_batch(
        client=[get_client(url) for url in server.base_urls],
        rows=[{"prompt": "Explain LoRA"}],
        model=server.served_model_name,
        params=SamplingParams(max_tokens=512, temperature=0.7),
    )
```

## Try it without a GPU

```bash
python examples/cpu_demo.py
```

This runs a real batch job against a small fake server that returns broken JSON, goes down for a moment
and rejects four rows. Running the job again sends only those four requests and completes the file.

## Models

Qwen3 (0.6B, 1.7B, 4B, 8B, 14B, 32B), Llama 3 (1B, 3B, 8B), Qwen3.5 (9B, 35B-A3B), Gemma 4 (26B-A4B, 31B), OLMo 2 and 3 (7B, 13B, 32B),
DeepSeek-R1-Distill-Llama-8B, DeepSeek-V4-Flash and GLM-5.3-Flash.

A preset is a short YAML file in [`configs/models/`](configs/models). [Benchmarks](docs/benchmarks.md)
has the throughput of the larger ones.
Llama models are gated: accept the license on Hugging Face and set `HF_TOKEN`.

## Troubleshooting

| Problem | Try |
|---|---|
| The server doesn't become ready | read `logs/inference-<model>-<port>.log`; the largest models take up to 15 minutes to start |
| Out of memory | `--max-model-len`, `--gpu-memory-utilization` or more GPUs |
| `docker: permission denied` | add your user to the `docker` group |
| Answers are cut off (`finish_reason: length`) | raise `--max-tokens`, or add `--retry-on empty,length` |
| Resuming is refused | the model, image or settings changed; write to a new file or pass `--allow-mixed` |
| You want the exact Docker command | add `--dry-run` to `inference serve` |

## Documentation

- [Batch generation](docs/batch.md): all commands, formats and options
- [Serving](docs/serving.md): model weights, logs, container details
- [Benchmarks](docs/benchmarks.md): GPU layouts and throughput

## Related

[finetune-library](https://github.com/psidharth567/finetune-library) (CPT, SFT, DPO) and
[grpo-library](https://github.com/psidharth567/grpo-library) (reinforcement learning).

## License

[Apache-2.0](LICENSE). `src/inference_lib/encoding` is DeepSeek's reference prompt encoder and keeps its
original license.
