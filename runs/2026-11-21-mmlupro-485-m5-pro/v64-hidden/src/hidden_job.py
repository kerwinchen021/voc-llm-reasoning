"""v64: residual-stream vectors at the end of every v63 sample (after its final answer), for a learned answer-confidence
probe (weighted voting / value-of-another-sample). Prefill only, no generation.
For each samples_T*.jsonl in STAGE_DIR: text = prompt + think + closing + answer_text (+ forced short answer when the sample
had no \\boxed{}), forward pass, take the last-token state at layers L/2 and 3L/4 -> OUT/<stage>/hidden_T*.npy (float16,
rows in file order, deduplicated by (id,k)) + index_T*.json. Resumable per temperature.
Usage: python hidden_job.py MODEL_DIR OUT_DIR STAGE_DIR [STAGE_DIR ...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")


def main():
    model_dir, out = Path(sys.argv[1]), Path(sys.argv[2]); stages = [Path(x) for x in sys.argv[3:]]
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
    Q = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
    nl = model.config.num_hidden_layers; layers = (nl // 2, (3 * nl) // 4)
    for st in stages:
        for f in sorted(st.glob("samples_T*.jsonl")):
            T = f.name[len("samples_T"):-len(".jsonl")]
            o = out / st.name; o.mkdir(parents=True, exist_ok=True)
            if (o / f"hidden_T{T}.npy").exists(): continue
            FF = {}
            ff = st / f"forced_T{T}.jsonl"
            if ff.exists():
                for l in ff.open(): x = json.loads(l); FF[(x["id"], x["k"])] = x["forced"]
            rows, seen = [], set()
            for l in f.open():
                d = json.loads(l)
                if (d["id"], d["k"]) in seen: continue
                seen.add((d["id"], d["k"])); rows.append(d)
            texts = []
            for d in rows:
                base = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=Q[d["id"]]["question"])}],
                                               add_generation_prompt=True, enable_thinking=True, tokenize=False)
                t = base + d["think"] + ("\n\n" if d["closed"] else "\n</think>\n\n") + d["answer_text"]
                if d["boxed"] is None:
                    fa = d.get("forced") if "forced" in d else FF.get((d["id"], d["k"]))
                    if fa is not None: t += "\n\nThe final answer is $\\boxed{" + fa + "}$"
                texts.append(t)
            H = np.zeros((len(texts), 2, model.config.hidden_size), np.float16); i, b, t0 = 0, 32, time.time()
            while i < len(texts):
                ids = [tok(x, add_special_tokens=False).input_ids for x in texts[i:i + b]]; L = max(map(len, ids))
                inp = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids], device="cuda")
                att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device="cuda")
                try:
                    with torch.inference_mode():
                        hs = model(input_ids=inp, attention_mask=att, position_ids=(att.cumsum(-1) - 1).clamp_min(0),
                                   output_hidden_states=True, logits_to_keep=1).hidden_states
                except torch.OutOfMemoryError:
                    del inp, att; torch.cuda.empty_cache(); b = max(1, b // 2); time.sleep(5); continue
                H[i:i + len(ids)] = torch.stack([hs[l][:, -1] for l in layers], 1).float().cpu().numpy().astype(np.float16)
                del hs; i += len(ids)
                if (i // b) % 50 == 0: print(json.dumps(dict(stage=st.name, T=T, done=i, total=len(texts), s=round(time.time() - t0))), flush=True)
            np.save(o / f"hidden_T{T}.tmp.npy", H); (o / f"hidden_T{T}.tmp.npy").rename(o / f"hidden_T{T}.npy")
            (o / f"index_T{T}.json").write_text(json.dumps([[d["id"], d["k"]] for d in rows]))
            print(json.dumps(dict(stage=st.name, T=T, saved=len(rows), layers=layers)), flush=True)
    (out / "DONE").write_text("ok")


if __name__ == "__main__":
    main()
