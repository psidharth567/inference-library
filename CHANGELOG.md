# Changelog

## Unreleased

### Added
- `examples/cpu_demo.py`, a batch job against a faulty fake server.
- `INFERENCE_SHARED_DIRS`, to warn about paths that other nodes can't see.
- Apache-2.0 license.

### Changed
- With fewer GPUs than a preset needs, tensor parallelism is lowered to fit instead of failing.

### Removed
- The `glm-5.3-flash-legacy` and `deepseek-v4-flash-legacy` presets. Their images were never published.

## 0.3.0

- Output validation with re-asking, server watchdog, multi-node batches, run metadata, several samples
  per prompt and multi-turn input.
- Presets for the OLMo base models.

## 0.2.0

- First public version.
