"""Explicit analysis profile for a separately frozen Crossfit follow-up pilot.

Use an analysis copy; summary regeneration writes to the input directory.
Original GainCost is a matched-data control, not the candidate in this profile.
Configuration is process-local; invoke as a separate CLI, not a concurrent API.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import plot_gain_study as charts
from scripts import plot_tradeoff_decisions as decisions
from scripts.audit_compare_study import digest,require


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--font-path');args=parser.parse_args()
    charts.OURS='VoC_Crossfit_';charts.PRIMARY=charts.OURS+'lambda_0.1'
    old_family=charts.family
    charts.family=lambda name:'PreviousGainCost' if name.startswith('VoC_GainCost_') else old_family(name)
    charts.FAMILIES['GainCost']=('#2563eb','*','Crossfit shared-head controller (ours)')
    charts.FAMILIES['PreviousGainCost']=('#be185d','v','Original GainCost, same training data')
    report=charts.analyze(args.input)
    require(report['questions'] in (30,50) and not report['fixture_preview'],'Wrong follow-up pilot cohort')
    report.update(analysis_role='followup-pilot',candidate_prefix=charts.OURS,
        profile_source_sha256=digest(__file__),original_endpoints_replaced=False,
        note='Separate training-refinement pilot; retain original primary50 and pooled150 negative/uncertain findings.')
    destination=Path(args.output);destination.mkdir(parents=True,exist_ok=False)
    (destination/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for metric in charts.METRICS:charts.plot_frontier(report,metric,destination)
    charts.plot_quality(report,destination)
    decisions.MODES=tuple((name.replace('VoC_GainCost_','VoC_Crossfit_'),color,key)
                           for name,color,key in decisions.MODES)
    relative=decisions.analyze(args.input,destination/'analysis.json')
    relative['profile_source_sha256']=digest(__file__)
    (destination/'decision-tradeoff.json').write_text(json.dumps(relative,indent=2,allow_nan=False)+'\n')
    decisions.render(relative,destination,'zh' if args.font_path else 'en',args.font_path)
    print(json.dumps({'questions':report['questions'],'policies':len(report['points']),'role':'followup-pilot'}))


if __name__=='__main__':main()
