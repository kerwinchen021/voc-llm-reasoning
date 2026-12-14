import json, random, math
from pathlib import Path
out = Path("/tmp/v61/synth/batches"); 
def row(qid, seed, rng):
    hard = rng.random()                       # latent difficulty; visible (noisily) through lp_mean
    cps = {}
    for t in (64, 128, 256):
        p_stop = max(0.05, 0.85 - hard * (0.9 - 0.25 * math.log2(t / 64)))   # thinking longer helps hard questions
        lp = -0.2 - 1.5 * hard + rng.gauss(0, .2)
        cps[str(t)] = dict(reasoning=t, finish="length", features=[math.log1p(t)] + [rng.random() for _ in range(8)],
                           signals=dict(n=t, lp_mean=lp, lp_min=lp - 1, ent_mean=-lp, lp_tail=lp, ent_tail=-lp),
                           probe=dict(n=4, lp=[lp/3]*4, ent0=-lp, conf=lp/3, correct=rng.random() < p_stop - .1, text=""),
                           stop=dict(correct=rng.random() < p_stop, cost=t + 260, route="stop", accepted="", prefix=t, late=False),
                           verify=dict(correct=rng.random() < p_stop + .05, cost=t + 330, route="stop", accepted="", prefix=t + 67, late=False))
    return dict(checkpoints=cps, restart=dict(correct=rng.random() < 0.85 - 0.9 * hard, cost=320, route="stop", accepted="", prefix=64, late=False))
rng = random.Random(0)
for panel, n, seeds in (("mmlupro477", 96, (103303, 103307)), ("tabmwp623", 96, (103303, 103307)), ("train-tabmwp-free", 160, (103303,))):
    for off in range(0, n, 16):
        for s in seeds:
            ids = [f"{panel}:{i}" for i in range(off, off + 16)]
            f = out / panel / f"{off // 16:03d}-{s}.json"; f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(dict(panel=panel, ids=ids, seed=s, rows=[row(q, s, rng) for q in ids])))
o = Path("/tmp/v61/synth_o70/batches/x"); o.mkdir(parents=True, exist_ok=True)
for panel in ("mmlupro477", "tabmwp623"):
    for s in (103303, 103307):
        rows = [dict(seed=s, correct=rng.random() < .45, full_generated_tokens=730) for _ in range(96)]
        (o / f"{panel}-{s}.json").write_text(json.dumps(dict(panel=panel, arms=dict(original70=dict(rows=rows)))))
print("synthetic written")
