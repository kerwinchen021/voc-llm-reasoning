"""Run a frozen 384/512 policy with a continuous initial request and metered recovery."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from mmlupro_bounded_correction import correction
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_frozen_gate import predict
from mmlupro_cap512_joint_routing import decision_features
from mmlupro_cap512_live_gate import BOX, blind_retry, choose_values, collect as legacy_collect, resume
from mmlupro_cap512_raw_readout import CUE
from mmlupro_cap_checkpoint_decode import decode
from mmlupro_route_confirmation import late_choice, options


EXTEND = "continue_to_512"
EARLY_READOUTS = {"readout_384":"raw_readout_384","guarded_readout_384":"raw_guarded_readout_384"}
EARLY_STOPS = ("end_with_384_recovery",*EARLY_READOUTS)


def early_choice(gate,subject,answer,categories):
    """Use the same net accuracy and generated-cost utility as the early development fit."""
    features,_ = decision_features(subject,{"answer":answer},True)
    x = np.r_[features,[subject["category"]==category for category in categories]]
    price = gate["price"]
    best,action = 0.,EXTEND
    for candidate,fit in gate["actions"].items():
        assert candidate in EARLY_STOPS and len(x)==len(fit["mean"])==len(fit["scale"])
        gain,cost = np.r_[1.,(x-fit["mean"])/fit["scale"]] @ fit["coefficients"]
        utility = gain-price*cost
        if utility>best:
            best,action = utility,candidate
    return action


def read_selected(meter, v60, scorer, jobs, pairs, states, answers, actions, output):
    suffix = meter.encode(CUE)
    requests = [(v60.short.complete_state_input(meter,states[i])+answers[i]["token_ids"]+suffix,
                 options(pairs[i][0].question)) for i in jobs]
    receipts = {}
    for i,r in zip(jobs,choose_values(meter,scorer,requests),strict=True):
        adopted = "_guarded_" not in actions[i] or r["margin"]>=READOUT_MARGIN
        receipts[i] = dict(r,adopted=adopted)
        if adopted:
            output[i] = BOX+r["value"]+"}"
    return receipts


def collect(backend, q, v60, plan, scorer, pairs, subjects, weights, fold):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    gate = weights["folds"][str(fold)]
    early = gate.get("early")
    if not early or early["price"] is None or not early["actions"]:
        return legacy_collect(backend,q,v60,plan,scorer,pairs,subjects,weights,fold)
    assert len(pairs)==len(subjects)
    categories = weights["categories"]
    meter = RequestLedger(backend)
    start = perf_counter()
    states = v60.checkpoint(meter,pairs,64)
    choices = {}

    def extend(index,tokens,text):
        answer = dict(token_ids=list(tokens),text=text,finish_reason="length")
        choice = early_choice(early,subjects[index],answer,categories)
        choices[index] = choice
        return choice==EXTEND

    answers,stage = decode(meter,v60,pairs,states,extend)
    assert stage["checkpoints"]==len(choices)
    assert stage["continued"]==sum(action==EXTEND for action in choices.values())
    actions = ["fixed_512"]*len(pairs)
    output = [None]*len(pairs)
    capped = {i for i,a in enumerate(answers) if a and a["finish_reason"]=="length"}
    resumed,raw = [],[]
    for i in sorted(capped):
        earlier = choices.get(i,EXTEND)
        if earlier!=EXTEND:
            actions[i] = EARLY_READOUTS.get(earlier,earlier)
        else:
            actions[i] = predict(gate,categories,subjects[i],{"answer":answers[i]},gate["continuation"]["actions"])
        if actions[i].startswith("raw_"):
            raw.append(i)
        elif earlier==EXTEND and actions[i]!="fixed_512":
            resumed.append(i)
    receipts = read_selected(meter,v60,scorer,raw,pairs,states,answers,actions,output)
    extra_in = sum(r["submitted"] for r in receipts.values())
    extra_out = sum(r["generated"] for r in receipts.values())
    if resumed:
        chosen,paid_in,paid_out = resume(meter,v60.short,scorer,[pairs[i] for i in resumed],
            [dict(answer=answers[i],state=states[i].to_dict()) for i in resumed],[actions[i] for i in resumed])
        extra_in += paid_in
        extra_out += paid_out
        for local,value in chosen.items():
            output[resumed[local]] = BOX+value+"}"
    fallback = [i for i,value in enumerate(output) if value is None]
    finalized = []
    if fallback:
        group = [pairs[i] for i in fallback]
        group_states = [states[i] for i in fallback]
        finalized = v60.candidate(meter,q,group,group_states,[answers[i] for i in fallback],plan["locked_v60_arm"])
        paid_in,paid_out = late_choice(meter,v60.short,group,group_states,finalized,scorer)
        extra_in += paid_in
        extra_out += paid_out
    retries = defaultdict(list)
    for i,row in zip(fallback,finalized,strict=True):
        output[i] = row["accepted"]
        if i not in capped and answers[i] is not None:
            actions[i] = predict(gate,categories,subjects[i],row,gate["restart"]["actions"])
            retries[actions[i]].append((i,row))
    if short_jobs := retries.get("restart_short"):
        prior_in,prior_out = meter.submitted,meter.generated
        trials,_ = correction(meter,v60.short,scorer,[pairs[i][0] for i,_ in short_jobs],
                               [row for _,row in short_jobs],"restart_short",pairs[0][1])
        extra_in += sum(row["submitted"] for row in trials)-(meter.submitted-prior_in)
        extra_out += sum(row["generated"] for row in trials)-(meter.generated-prior_out)
        for (i,_),trial in zip(short_jobs,trials,strict=True):
            output[i] = BOX+trial["choice"]+"}"
    if blind_jobs := retries.get("blind_readout_224"):
        chosen,paid_in,paid_out = blind_retry(meter,v60.short,scorer,[pairs[i] for i,_ in blind_jobs])
        extra_in += paid_in
        extra_out += paid_out
        for local,value in chosen.items():
            output[blind_jobs[local][0]] = BOX+value+"}"
    seconds = perf_counter()-start
    rows = []
    for i,((problem,seed),answer,text) in enumerate(zip(pairs,answers,output,strict=True)):
        row = dict(id=problem.id,seed=seed,action=actions[i],answer=text,correct=int(v60.short.score(problem,text)),
                   checkpoint_action=choices.get(i),initial_answer_tokens=len(answer["token_ids"]) if answer else 0)
        if i in receipts:
            row["raw_readout"] = receipts[i]
        rows.append(row)
    return dict(rows=rows,generated=meter.generated+extra_out,submitted=meter.submitted+extra_in,
                decode_requests=meter.calls,checkpoint=stage,seconds=seconds)
