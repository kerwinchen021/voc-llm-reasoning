"""Retain all29 earlier development candidates when checking the simple control."""
import json
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.transition_gain_data import paired_items,historical_controls as previous_controls


def historical_controls(new):
    controls,hashes=previous_controls(new)
    path=Path('artifacts/transition-gain-development-20261112/run/REPORT.json')
    report=json.loads(path.read_text());require(len(report['trials'])==8,'Changed transition bank')
    for trial in report['trials']:
        for point in trial['operating_points']:
            aa=point['actions'];require(len(aa)==len(new)==256,'Changed transition training cohort')
            quality=float(np.mean([r['observed'][a][0] for r,a in zip(new,aa)]))
            tokens=float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(new,aa)]))
            require(abs(quality-point['mc_accuracy'])<1e-12 and abs(tokens-point['mc_full_generated_tokens'])<1e-9,'Previous transition point differs')
            controls.append(dict(name=f'transition:candidate{trial["index"]}:price{point["price"]}',mc_accuracy=quality,mc_full_generated_tokens=tokens))
    require(len(controls)==261,'Retain all29 prior candidates and9 prices')
    hashes[str(path)]=digest(path)
    return controls,hashes
