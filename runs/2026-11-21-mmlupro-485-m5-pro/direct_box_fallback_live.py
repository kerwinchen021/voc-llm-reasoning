"""Execute the fixed direct-short-only fallback after the original fused policy."""
from time import perf_counter

from mmlupro_blind_fusion_live import collect
from mmlupro_blind_restart import JOB, PROMPT
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_confirmation import baseline
from mmlupro_exact_correction import stem
from mmlupro_prompt_native_live import choose_entry
from mmlupro_route_confirmation import options
from voc_baseline.inference import derived_seed


class ShortAnswerObserver:
    def __init__(self,backend,pairs,assigned):
        self.backend=backend
        self.expected={(derived_seed(seed,p.id,JOB),tuple(backend.prepare_control(stem(p.question)+"\n\n"+PROMPT))):p
                       for (p,seed),action in zip(pairs,assigned,strict=True) if action=="blind_112"}
        self.draws={}

    def __getattr__(self,name):
        return getattr(self.backend,name)

    def generate_to_box(self,requests,**kwargs):
        draws=self.backend.generate_to_box(requests,**kwargs)
        for (tokens,cap,seed,_),draw in zip(requests,draws,strict=True):
            if cap!=112:continue
            problem=self.expected.get((seed,tuple(tokens)))
            if problem is not None:
                assert problem.id not in self.draws
                self.draws[problem.id]=draw.text
        return draws


def candidate(backend,q,v60,plan,scorer,pairs,subjects,weights,rule):
    started=perf_counter()
    assigned=choose_entry(subjects,weights["entry_categories"],weights["folds"]["0"]["entry"])
    observer=ShortAnswerObserver(backend,pairs,assigned)
    base=collect(observer,q,v60,plan,scorer,pairs,subjects,weights,rule)
    assert len(observer.draws)==sum(a=="blind_112" for a in assigned)
    selected=[]; results=[]
    for (problem,seed),row,action in zip(pairs,base["rows"],assigned,strict=True):
        assert row["id"]==problem.id and row["seed"]==seed and row["entry_action"]==action
        direct=False
        if action=="blind_112":
            value=proposal(v60.short.complete_box(observer.draws[problem.id]) or "",options(problem.question))
            direct=value is not None
            if direct:
                assert row["answer"]==r"\boxed{"+value+"}"
                selected.append((problem,seed))
        results.append(dict(row,original_fallback=direct))
    fallback=baseline(backend,q,v60,selected) if selected else None
    if fallback:
        upgraded={row["problem_id"]:row for row in fallback["rows"]}
        assert len(upgraded)==len(selected)
        for row in results:
            if row["original_fallback"]:
                old=upgraded[row["id"]]
                assert old["seed"]==row["seed"]
                row.update(first_answer=row["answer"],answer=(old["raw"].get("answer") or {}).get("text",""),
                           correct=int(old["correct"]))
    return dict(rows=results,base=base,fallback=fallback,
                generated=base["generated"]+(fallback["generated"] if fallback else 0),
                submitted=base["submitted"]+(fallback["submitted"] if fallback else 0),
                seconds=perf_counter()-started)
