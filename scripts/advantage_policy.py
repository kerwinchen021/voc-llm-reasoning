"""Choose physical batches using directly estimated gains over STOP."""
import numpy as np
from scripts.audit_compare_study import require
from scripts.batch_tail_allocator import candidate_plans
from scripts.batch_tail_cost import predict as physical
from scripts.restart_risk_policy import inflate
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, available
from scripts.advantage_design import TRAIN_ACTIONS


def plan(values, states, cost, price, prefix_seconds=0., feature_seconds=0., controller_reserve_seconds=.2):
    require(0 <= price <= 1 and len(values) == len(states) and 0 < len(states) <= 8, 'Invalid advantage batch')
    allowed = [[ACTION_IDS.index(a) for a in available(s) if a in TRAIN_ACTIONS] for s in states]
    refs = [ACTION_IDS.index(REFERENCE) if REFERENCE in available(s) else 0 for s in states]
    # This strong confidence control is retained as an explicit candidate plan.
    confidence = [0 if v['STOP'].get('prior_stop_probability', v['STOP']['probability']) >= .8 or r == 0 else r
        for v, r in zip(values, refs)]
    gains = np.array([[v[a]['gain_over_stop'] for a in ACTION_IDS] for v in values])
    require(np.isfinite(gains).all() and (gains[:, 0] == 0).all(), 'STOP must have exactly zero contrast')
    overhead = prefix_seconds+feature_seconds+controller_reserve_seconds
    anchor = physical(cost['point'], values, np.array([refs], np.int8))[0]+prefix_seconds
    tail = inflate(values, cost['token_tail'])
    tokens = np.array([[v[a]['action_tokens'] for a in ACTION_IDS] for v in values])
    prefix_tokens = np.mean([len(s.reasoning) for s in states])
    anchor_tokens = prefix_tokens+tokens[np.arange(len(states)), refs].mean()
    def evaluate(plans):
        quality = gains[np.arange(len(states))[None, :], plans].mean(1)
        mean = physical(cost['point'], values, plans)+overhead
        upper = np.maximum(mean, physical(cost['point'], tail, plans)+overhead+cost['residual_margin_seconds'])
        risk = mean+.2*(upper-mean)
        return quality, quality, risk
    plans, exact = candidate_plans(allowed, confidence, evaluate, anchor, 256)
    matched_plans=[[0 if v['STOP']['probability']>=threshold or r==0 else r for v,r in zip(values,refs)]
        for threshold in (.7,.8,.9)]
    plans=np.unique(np.r_[plans,np.asarray(matched_plans,np.int8)],axis=0)
    quality, _, risk = evaluate(plans)
    full_tokens = prefix_tokens+tokens[np.arange(len(states))[None, :], plans].mean(1)
    normalized = ((risk/np.maximum(anchor, .001)).sum(1)+full_tokens/max(anchor_tokens, 1))/3
    utility = quality-price*normalized
    i = int(np.lexsort((np.arange(len(plans)), normalized, -utility))[0]); chosen = plans[i]
    mean = physical(cost['point'], values, plans[[i]])[0]+overhead
    metadata = dict(policy='stop_relative_counterfactual_advantage_v1', price=price, search_exact=exact,
        candidate_plans=len(plans), predicted_gain_over_stop=float(quality[i]), predicted_full_generated_tokens=float(full_tokens[i]),
        reference_actions=[ACTION_IDS[j] for j in refs], reference_selected=bool(np.array_equal(chosen, refs)),
        reference_action_fraction=float(np.mean(chosen == refs)), confidence_plan_selected=bool(np.array_equal(chosen, confidence)),
        matched_confidence_plan_selected=bool(any(np.array_equal(chosen,p) for p in matched_plans)),
        fallback=False, hard_caps_enforced=False, hard_quality_floor_enforced=False,
        known_prefix_seconds=prefix_seconds, paid_feature_seconds=feature_seconds,
        controller_reserve_seconds=controller_reserve_seconds,
        scope='Predicted joint token/GPU-wall/latency utility; no guarantee of realized quality or cost.')
    return [ACTION_IDS[j] for j in chosen], dict(batch_seconds=float(mean[0]), mean_latency_seconds=float(mean[1])), metadata
