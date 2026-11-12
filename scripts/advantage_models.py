"""Opt-in candidate bank for a documented pretest semantic-feature amendment."""
from scripts import advantage_head as base
from scripts import semantic_advantage_head as semantic
from scripts.audit_compare_study import require

KINDS=(*base.KINDS,'semantic_ridge10','semantic_ridge100','semantic_boost40','full_ridge100','full_ridge1000')


def fit(items,values,kind,old_count=640,hidden=None):
    require(kind in KINDS,'Unknown contrast candidate')
    if kind.startswith(('semantic_','full_')):
        require(hidden is not None,'Semantic candidate needs exact frozen features')
        return semantic.fit(items,values,kind,hidden,old_count)
    return base.fit(items,values,kind,old_count)


def predict(model,states,values,hidden=None):
    if model['schema']=='semantic_stop_relative_advantage_v1':
        require(hidden is not None,'Semantic deployment must supply the paid causal features')
        return semantic.predict(model,states,values,hidden)
    return base.predict(model,states,values)
