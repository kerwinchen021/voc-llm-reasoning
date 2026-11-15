"""Extract causal summaries from exact saved prefixes; never generate answers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.backbone_runtime import PinnedFrozenFeatures
from voc_controller.pipeline import read_jsonl, write_json

BLOCKS = ["last", "mean", "half_change", "middle_mean", "layer_change"]


def summarize(final, middle, prompt_length):
    require(final.ndim == 2 and final.shape == middle.shape, "Mismatched layer shapes")
    require(0 < prompt_length < len(final), "Require a nonempty observed prefix")
    h = final[prompt_length:].astype(np.float32)
    m = middle[prompt_length:].astype(np.float32)
    cut = max(1, len(h)//2)
    delta = h[cut:].mean(0)-h[:cut].mean(0) if cut < len(h) else np.zeros(h.shape[1], np.float32)
    return np.stack([h[-1], h.mean(0), delta, m.mean(0), h.mean(0)-m.mean(0)])


def validate_rows(rows):
    require(len(rows) == 512 and len({r["id"] for r in rows}) == 512, "Expected exact 512 training states")
    for r in rows:
        require(set(r) == {"id", "prompt_ids", "prefix_ids", "prefix_finish"}, "Unexpected state fields")
        require(r["prompt_ids"] and 0 < len(r["prefix_ids"]) <= 128, "Invalid causal prefix")
        require(all(isinstance(t, int) and t >= 0 for t in r["prompt_ids"]+r["prefix_ids"]), "Invalid token IDs")


def run(input_path, protocol_path, output, deadline):
    require(not output.exists(), "Do not overwrite an earlier acquisition")
    protocol = json.loads(protocol_path.read_text())
    require(digest(input_path) == protocol["prefix_input_sha256"], "Changed exact prefix input")
    for name, sha in protocol["source_sha256"].items():
        require(digest(name) == sha, "Changed registered source")
    rows = read_jsonl(input_path); validate_rows(rows)
    output.mkdir(parents=True); started = time.perf_counter()
    extractor = PinnedFrozenFeatures(protocol["model_id"], protocol["revision"])
    torch = extractor.torch; result = []; middle_index = extractor.model.config.num_hidden_layers//2
    require(middle_index > 0, "Invalid model layer count")
    for i, row in enumerate(rows):
        require(time.time() < deadline, "Acquisition deadline reached")
        ids = row["prompt_ids"] + row["prefix_ids"]
        with torch.inference_mode():
            tensor = torch.tensor([ids], dtype=torch.long, device="cuda")
            out = extractor.model(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                  output_hidden_states=True, use_cache=False)
            final = out.last_hidden_state[0].float().cpu().numpy()
            middle = out.hidden_states[middle_index][0].float().cpu().numpy()
            result.append(summarize(final, middle, len(row["prompt_ids"])))
        del out, tensor, final, middle
        if (i+1) % 32 == 0:
            np.save(output/"features.npy", np.asarray(result, dtype=np.float32), allow_pickle=False)
            write_json(output/"progress.json", dict(completed=i+1, total=len(rows), elapsed_s=time.perf_counter()-started))
            print(json.dumps(dict(completed=i+1, elapsed_s=time.perf_counter()-started)), flush=True)
    features = np.asarray(result, dtype=np.float32)
    require(np.isfinite(features).all(), "Nonfinite hidden summaries")
    np.save(output/"features.npy", features, allow_pickle=False)
    write_json(output/"manifest.json", dict(status="complete", ids=[r["id"] for r in rows], blocks=BLOCKS,
        shape=list(features.shape), features_sha256=digest(output/"features.npy"),
        prefix_input_sha256=digest(input_path), protocol_sha256=digest(protocol_path),
        middle_hidden_state_index=middle_index, model=extractor.metadata,
        generated_tokens=0, answers_read=False, validation_used=False,
        pooling="Reasoning tokens only, after exact prompt; half change = second-half mean minus first-half mean; middle index = number of layers // 2",
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()), total_s=time.perf_counter()-started,
        finished_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("input", "protocol", "output"):p.add_argument("--"+n, type=Path, required=True)
    p.add_argument("--deadline-epoch", type=float, required=True)
    a=p.parse_args();run(a.input,a.protocol,a.output,a.deadline_epoch)
