# Candidate backbone compatibility audit

This is a CPU metadata and tokenizer audit, not a performance experiment. No
weights were loaded and no task answers were generated. `profiles.json` pins
four public models, their configuration/tokenizer hashes, reasoning boundaries,
and a minimal prompt round trip. The recorded revisions are immutable.

| Candidate | Architecture | Required prefix handling | GPU evaluation |
| --- | --- | --- | --- |
| Qwen3-0.6B | Qwen3 | Append the opening reasoning marker | Separate registered pilot in progress |
| Qwen3-1.7B | Qwen3 | Append the opening reasoning marker | Pending |
| Qwen3-4B | Qwen3 | Append the opening reasoning marker | Pending |
| DeepSeek-R1-Distill-Llama-8B | Llama | Preserve the native opening marker | Pending |

All four tokenizers passed the exact prompt round trip and represent each
reasoning boundary as a single token. The Llama model's template already opens
the reasoning section, so blindly reusing the Qwen prompt adapter would duplicate
the marker. Its EOS differs too. Follow its own user-only prompt template; keep
all methods on a given backbone matched.

The current acquisition bank and frozen-feature extractor remain explicitly
bound to Qwen3-0.6B. Acceptance of the Qwen3 architecture by the generation backend
does **not** imply the entire pipeline is ready for the larger candidates.
The Llama backend needs an explicit adapter. Neither these checks nor published
model-card numbers establish cross-backbone controller gains.

Memory estimates multiply serialized parameter metadata by two bytes. Tied
tensors may be counted twice; these are not measured resident allocations.
KV cache, activations and an additional feature-model copy are excluded. In
particular, two resident copies of an approximately 8B model cannot fit the
current 24 GB GPU. A separate feature extraction phase, or a separately timed
offload design, must be validated before that configuration can run.

Subsequent comparisons must freeze each model revision, prompt adapter, precision,
sampling, output limits and baseline menu before confirmation. Report retraining,
target-model recalibration and zero-shot transfer separately. Use per-model paired
quality/cost intervals and preserve failures. Across tokenizers, tokens are not
equivalent FLOPs; report elapsed time and full resource overhead separately.

Reproduce the metadata audit with an isolated CPU environment containing
`transformers==4.57.6`, `huggingface-hub==0.36.0`, `tokenizers==0.22.2`, and
`jinja2==3.1.6`:

```bash
python -m scripts.capture_backbone_profiles \
  --output artifacts/new-backbone-audit --cache work/tokenizer-audit-cache
```

Sources: [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B),
[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), and
[DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B).
