"""Test fixed agreement policies on paid development trajectories."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from hashlib import sha256


def audit(path):
    names=("PROMPT_OPTION_MARGIN","PROGRESSIVE_READOUT","FIRST_STATE_READOUT")
    files=[path/(name+".json") for name in names]
    digests={f.name:sha256(f.read_bytes()).hexdigest() for f in files}
    prompt,early,late=(json.loads(f.read_bytes()) for f in files)
    assert early["source_sha256"]==digests[files[-1].name] and early["model"]==late["model"]==prompt["model"]
    panels={}
    for panel in ("old","fresh"):
        first=prompt[panel]["measured"];mid=early[panel];last=late[panel]["cases"]
        assert len(first)==96 and len(mid)==192 and mid.keys()==last.keys()
        assert prompt[panel]["roster_sha256"]==late[panel]["roster_sha256"]
        table=defaultdict(lambda:defaultdict(Counter));groups=defaultdict(lambda:defaultdict(Counter))
        for uid,second in mid.items():
            key,seed=uid.rsplit("/",1);one=first[key];three=last[uid]
            for name,left,right,cut in (("prompt_128",one,second,128),("128_256",second,three,256)):
                assert (left["choice"]==right["choice"])==(left["answer"]==right["answer"])
                agree=left["choice"]==right["choice"]
                group=groups[name][seed+("/agree" if agree else "/differ")]
                group.update(n=1,correct=right["correct"],original=three["original_correct"])
                # After querying the 128-token checkpoint, resuming native reasoning
                # requires another submission of the original prompt and 128 tokens.
                reissue=(three["prefix_submitted"]+128) if cut==256 or not agree else 0
                gen=left["generated"]+right["generated"]
                sub=left["submitted"]+right["submitted"]+reissue
                if agree:
                    gen+=128 if cut==128 else three["prefix_generated"]
                    sub+=three["prefix_submitted"]
                else:
                    gen+=three["original_gen"];sub+=three["original_sub"]
                s=table[name][seed]
                s.update(n=1,correct=right["correct"] if agree else three["original_correct"],
                         generated=gen,total=gen+sub,control_correct=three["original_correct"],
                         control_generated=three["original_gen"],control_total=three["original_gen"]+three["original_sub"])
        panels[panel]=dict(policies=table,groups=groups)
    result=dict(development=True,panels=panels,source_sha256=digests,runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Accept matching choices; if they differ use Original70 on the continuing trajectory. Charge both readouts, prompt resubmissions and the whole chosen branch. Component replay; policy wall time unmeasured.")
    out=path/"CHECKPOINT_AGREEMENT.json"
    tmp=out.with_suffix(".next");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(out)
    print(panels["fresh"]["policies"])


if __name__=="__main__":audit(Path(sys.argv[1]))
