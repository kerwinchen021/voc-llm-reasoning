"""v61 per-step VoC: counterfactual action tables at every reasoning checkpoint (development + training pool).

For every (question, seed) the model thinks once; at each checkpoint t in CHECKPOINTS the job executes every
terminal action from that exact state, reusing v60's own code for answering (forced answer <= CAP, interpret,
short repair, rare restart/fallback via the frozen Original70 controller, late option choice):
  STOP(t)    : answer now from the t-token prefix                      (STOP at 64 == v60 p64_c512 exactly)
  VERIFY(t)  : append a self-check cue, think VERIFY_EXTRA more tokens, then answer
  CONTINUE   : implicit - the next checkpoint's state (cost = extra thinking tokens)
  RESTART    : fresh seed, 64-token prefix, answer (charged on top of the abandoned prefix at replay time)
For each state we also keep the 10 original prefix features and per-token log-prob / entropy summaries,
so a controller can be fitted and any greedy / Softmax sequential policy replayed offline.

One JSON per (panel, batch of 16, seed); existing valid files are skipped (resumable).
Usage (package dir): ./run_collect.sh <model_dir> <output_dir> [--smoke]
"""
import argparse
import fcntl
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from mmlupro_blind_option_vectors import atomic
from mmlupro_fusion_replication_portable import load_package
from mmlupro_route_confirmation import late_choice
from mmlupro_v60_submitted_audit import read
from torch_numeric_readout import score_letter_batch
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc

CHECKPOINTS = (64, 128, 256)
CAP = 512
VERIFY_EXTRA = 64
VERIFY_CUE = "\n\nWait, let me double-check the calculation so far.\n"
RESTART_SALT = 7919
PROBE = 24
INDUCE = "The final answer is $\\boxed{"
BATCH = 16
PLAN = dict(phase="v61-collect", arm="greedy", checkpoints=CHECKPOINTS, cap=CAP, verify_extra=VERIFY_EXTRA,
            verify_cue=VERIFY_CUE, restart_salt=RESTART_SALT, batch=BATCH, probe=PROBE, induce=INDUCE)


class Recorder(dict):
    """Signals keyed per Generation object (identical short outputs would collide when keyed by tokens)."""
    def __init__(self):
        super().__init__()
        self.by_obj, self.last = {}, None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.by_obj[id(self.last)] = value

    def clear(self):
        super().clear()
        self.by_obj.clear()


def install_recorder(backend, module):
    backend.signals = Recorder()
    original = module.Generation

    def make(*args, **kwargs):
        obj = original(*args, **kwargs)
        backend.signals.last = obj
        return obj
    module.Generation = make


def probe(backend, v60, pairs, states, greedy):
    """Cheap state observation: greedy trial answer (<= PROBE tokens) after closing the thinking, with log-probs."""
    induce = backend.encode(INDUCE)
    reqs = [(v60.short.complete_state_input(backend, s) + induce, PROBE, 0, greedy) for s in states]
    outs = backend.generate_to_box(reqs, leading=INDUCE)
    res = []
    for (p, _), o in zip(pairs, outs, strict=True):
        sig = backend.signals.by_obj.get(id(o)) or {}
        lp = [round(x, 4) for x in (sig.get("lp") or [])[:len(o.token_ids)]]
        res.append(dict(n=len(o.token_ids), text=o.text[:40], lp=lp, ent0=(sig.get("ent") or [None])[0],
                        conf=(sum(lp) / len(lp)) if lp else None, correct=bool(v60.short.score(p, INDUCE + o.text))))
    return res


def spec(package):
    s = json.loads((package / "COLLECT.json").read_text())
    assert s["panels"] and all(len(p) == 3 and p[2] for p in s["panels"]), s
    return s


def sig_summary(parts):
    lp = [x for p in parts if p for x in p["lp"]]
    ent = [x for p in parts if p for x in p["ent"]]
    if not lp:
        return dict(n=0)
    tail_lp, tail_ent = lp[-64:], ent[-64:]
    return dict(n=len(lp), lp_mean=sum(lp) / len(lp), lp_min=min(lp), ent_mean=sum(ent) / len(ent),
                lp_tail=sum(tail_lp) / len(tail_lp), ent_tail=sum(tail_ent) / len(tail_ent))


def finalize(backend, meter, v60, q, pairs, states, tag):
    """v60's answer path from the given states; returns one compact record per pair."""
    answers = v60.decode(meter, pairs, states, 0., CAP, PLAN["phase"] + "-" + tag)
    rows = v60.candidate(meter, q, pairs, states, answers, PLAN["arm"])
    late_choice(backend, v60.short, pairs, states, rows, score_letter_batch)
    out = []
    for (p, seed), s, row in zip(pairs, states, rows, strict=True):
        out.append(dict(correct=bool(row["correct"]), cost=int(row["output_tokens"]), route=row["route"],
                        accepted=row["accepted"][-80:], prefix=len(s.reasoning),
                        late=bool(row.get("late_readout"))))
    return out


def measure(backend, meter, q, v60, gate, extend, pairs, greedy):
    t0 = perf_counter()
    states = v60.checkpoint(meter, pairs, CHECKPOINTS[0])
    segs = [[backend.take(list(s.reasoning))] for s in states]
    table = [dict(checkpoints={}) for _ in pairs]
    prev = None
    for t in CHECKPOINTS:
        if prev is not None:
            old = states
            states = extend(backend, states, pairs, t)
            for i, (o, s) in enumerate(zip(old, states, strict=True)):
                if len(s.reasoning) > len(o.reasoning):
                    segs[i].append(backend.take(list(s.reasoning[len(o.reasoning):])))
        probes = probe(backend, v60, pairs, states, greedy)
        stop = finalize(backend, meter, v60, q, pairs, states, f"stop{t}")
        cue = backend.encode(VERIFY_CUE)
        live = [i for i, s in enumerate(states) if s.finish_reason == "length"]  # thinking still open
        verify = [None] * len(pairs)
        if live:
            vstates = [replace(states[i], reasoning=tuple(states[i].reasoning) + tuple(cue),
                               text=backend.tokenizer.decode(list(states[i].reasoning) + cue, skip_special_tokens=True),
                               finish_reason="length") for i in live]
            vpairs = [pairs[i] for i in live]
            vstates = extend_to(backend, extend, vstates, vpairs, VERIFY_EXTRA)
            for i, r in zip(live, finalize(backend, meter, v60, q, vpairs, vstates, f"verify{t}"), strict=True):
                verify[i] = r
        for i, s in enumerate(states):
            table[i]["checkpoints"][str(t)] = dict(
                reasoning=len(s.reasoning), finish=s.finish_reason,
                features=[round(float(x), 5) for x in gate.vector(s)],
                signals=sig_summary(segs[i]), probe=probes[i], stop=stop[i], verify=verify[i])
        prev = t
    rpairs = [(p, seed + RESTART_SALT) for p, seed in pairs]
    rstates = v60.checkpoint(meter, rpairs, CHECKPOINTS[0])
    restart = finalize(backend, meter, v60, q, rpairs, rstates, "restart")
    for i, r in enumerate(restart):
        table[i]["restart"] = r
    backend.signals.clear()
    return table, perf_counter() - t0


def extend_to(backend, extend, states, pairs, extra):
    """Extend every state by `extra` thinking tokens (states are already marked finish_reason='length')."""
    out = list(states)
    groups = {}
    for i, s in enumerate(states):
        groups.setdefault(len(s.reasoning) + extra, []).append(i)
    for cap, idx in groups.items():
        sub = extend(backend, [states[i] for i in idx], [pairs[i] for i in idx], cap)
        for i, s in zip(idx, sub, strict=True):
            out[i] = s
    return out


def problems(path):
    data, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(path)))
    return data


def plan_files(package, smoke, loader):
    s = spec(package)
    for name, path, seeds in s["panels"]:
        data = loader(package / path)
        if smoke:
            data = data[:BATCH]
        for offset in range(0, len(data), BATCH):
            for seed in (seeds[:1] if smoke else seeds):
                yield name, data, offset, seed, f"{name}/{offset // BATCH:03d}-{seed}.json"
        if smoke:
            break


def run(model, output, smoke, backend_factory=None, loader=problems):
    package = Path(__file__).resolve().parent
    if backend_factory is None:
        import torch
        from signal_backend import SignalBackend
        from stochastic_voc import evidence_restart as v60
        from stochastic_voc import continuation_gate as gate
        from stochastic_voc.verify_budgeted_online import extend
        from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
        prepared, _, _, _ = load_package(package / "base", model)
        q, _, sampling, _, binding = prepared
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The job must see exactly one leased CUDA card (CUDA_VISIBLE_DEVICES).")
        backend = SignalBackend(ModelConfig(id=str(model), revision=portable_voc.REVISION, device="cuda",
                                            dtype="float16", local_files_only=True), sampling)
        import signal_backend
        install_recorder(backend, signal_backend)
        from voc_baseline.config import SamplingConfig
        greedy = SamplingConfig(temperature=0.0, top_p=1.0, top_k=0)
        device = torch.cuda.get_device_name(0)
        make_meter = lambda: RequestLedger(backend)
    else:  # structural test without a model
        backend, q, v60, gate, extend, make_meter, binding, device, greedy = backend_factory()
    run_id = dict(sha256sums=portable_voc.hash_file(package / "SHA256SUMS"), runtime=binding,
                  q=getattr(q, "sha256", None), device=device, smoke=smoke, plan=PLAN,
                  collect=portable_voc.hash_file(package / "COLLECT.json"))
    run_id = json.loads(json.dumps(run_id))  # compare like-for-like with what was written (tuples -> lists)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    todo = list(plan_files(package, smoke, loader))
    receipts = {}
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, data, offset, seed, rel in todo:
            file = output / "batches" / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            batch = data[offset:offset + BATCH]
            ids = [p.id for p in batch]
            if file.exists():
                try:
                    b = read(file)
                    valid = (b["binding"], b["ids"], b["seed"]) == (run_id, ids, seed)
                except Exception:
                    valid = False
                if not valid:
                    file.rename(file.with_suffix(".stale"))
            if not file.exists():
                backend.signals.clear()
                meter = make_meter()
                table, seconds = measure(backend, meter, q, v60, gate, extend, [(p, seed) for p in batch], greedy)
                atomic(file, dict(binding=run_id, panel=name, ids=ids, seed=seed, rows=table, seconds=seconds,
                                  generated=getattr(meter, "generated", None), submitted=getattr(meter, "submitted", None)))
            receipts[rel] = portable_voc.hash_file(file)
            atomic(manifest, dict(status="running", target=len(todo), done=len(receipts), receipts=receipts, binding=run_id))
            print(json.dumps(dict(done=len(receipts), target=len(todo), file=rel)), flush=True)
        atomic(manifest, dict(status="complete", target=len(todo), done=len(receipts), receipts=receipts, binding=run_id))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path); ap.add_argument("output", type=Path); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model.resolve(), a.output.resolve(), a.smoke)
