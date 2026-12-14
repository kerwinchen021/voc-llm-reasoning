"""Check immutable pilot raw data and every exported numeric/figure artifact."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
from scripts.audit_compare_study import digest, require
from scripts.restart_risk_design import ART

STEMS = ('all-measured-configurations', 'experiment-1-equal-accuracy',
    'experiment-2-equal-budget', 'experiment-3-joint-resources',
    'primary-contrast-intervals', 'controlled-slice-fits', 'batch8-resource-breakdown')
TOKEN_STEMS = ('experiment-1-equal-accuracy-tokens',
    'experiment-2-equal-token-budget', 'experiment-3-token-accuracy-contours')


def validate(public, visual_qa_confirmed=False):
    public = Path(public)
    audit = json.loads((public/'AUDIT.json').read_text())
    analysis = json.loads((public/'analysis.json').read_text())
    require(audit['status'] == 'passed' and analysis['source_audit_sha256'] == digest(public/'AUDIT.json')
        and analysis['questions'] == 64 and len(analysis['points']) == 16
        and analysis['registered_restart_risk'] and analysis['bootstrap_draws'] == 10000,
        'Changed passed pilot analysis')
    imported = json.loads((public/'IMPORT_FULL.json').read_text())
    for name, sha in imported['imported_raw_sha256'].items():
        require(digest(public/'run'/name) == sha, 'Raw imported bytes changed')
    for folder, proofname in (('tables', 'TABLE_PROVENANCE.json'), ('figures', 'FIGURE_PROVENANCE.json')):
        proof = json.loads((public/folder/proofname).read_text())
        require(proof['source_analysis_sha256'] == digest(public/'analysis.json'), 'Export analysis changed')
        for name, sha in proof['files' if folder == 'tables' else 'figures'].items():
            require(digest(public/folder/name) == sha, 'Exported artifact bytes changed')
    with (public/'figures/measurements.csv').open() as f: points = list(csv.DictReader(f))
    require(len(points) == len({r['configuration_id'] for r in points}) == 16, 'Lost measured CSV configurations')
    for row, expected in zip(points, analysis['points']):
        require(row['configuration_id'] == expected['configuration_id'], 'Measurement CSV order changed')
        for key, value in expected.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                require(abs(float(row[key])-value) <= 1e-12*max(1, abs(value)), 'Numeric CSV measurement changed')
    diagnostics = json.loads((public/'DEPLOYMENT_DIAGNOSTICS.json').read_text())
    require(diagnostics['audit_sha256'] == digest(public/'AUDIT.json'), 'Decomposition audit changed')
    require(len(diagnostics['configurations']) == 16, 'Incomplete decomposition')
    for row in diagnostics['configurations']:
        p = next(v for v in analysis['points'] if v['configuration_id'] == row['configuration_id'])
        require(abs(sum(row['gpu_usd_per_1000_components'].values())-1000*p['gpu_usd_per_query']) < 1e-12
            and abs(sum(row['mean_latency_seconds_components'].values())-p['request_latency_mean_seconds']) < 1e-8,
            'Decomposition does not conserve measured resources')
    images = {}
    require(len(list((public/'figures').glob('*.png'))) == len(STEMS), 'Unexpected or missing PNG set')
    for stem in STEMS:
        with Image.open(public/'figures'/(stem+'.png')) as im:
            require(im.width >= 2000 and im.height >= 1000, 'Low-resolution figure')
            images[stem] = {'width': im.width, 'height': im.height}; im.verify()
        require((public/'figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF-'), 'Invalid PDF companion')
        require(ET.parse(public/'figures'/(stem+'.svg')).getroot().tag.endswith('svg'), 'Invalid SVG companion')
    token = json.loads((public/'TOKEN_EXPERIMENTS.json').read_text())
    require(token['status'] == 'complete' and token['questions'] == 64
        and token['backbones'] == 1 and token['configurations'] == 16
        and len(token['candidate_ids']) == 6 and len(token['baseline_ids']) == 10
        and token['source_analysis_sha256'] == digest(public/'analysis.json')
        and token['source_sha256'] == digest('scripts/analyze_token_tradeoff.py'),
        'Changed token-controlled experiment')
    for folder, proofname in (('token-tables', 'TOKEN_PROVENANCE.json'),
                             ('token-figures', 'TOKEN_FIGURE_PROVENANCE.json')):
        proof = json.loads((public/folder/proofname).read_text())
        require(proof['source_analysis_sha256'] == digest(public/'analysis.json'),
            'Token exports use another analysis')
        for name, sha in proof['files'].items():
            require(digest(public/folder/name) == sha, 'Token export bytes changed')
        if folder == 'token-figures':
            require(proof['source_token_report_sha256'] == digest(public/'TOKEN_EXPERIMENTS.json')
                and proof['source_sha256'] == digest('scripts/plot_token_tradeoff.py')
                and proof['actual_measurements'] == 16 and proof['backbones'] == 1
                and proof['observations_added'] is False, 'Token figure provenance differs')
    for name, key in (('equal-accuracy', 'equal_accuracy'),
                      ('equal-token-budget', 'equal_token_budget'),
                      ('measured-equal-accuracy-pairs', 'all_measured_equal_accuracy_pairs')):
        with (public/'token-tables'/(name+'.csv')).open() as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == len(token[key]), 'Token table rows missing')
        for row, expected in zip(rows, token[key]):
            for key, value in expected.items():
                actual = row[key]
                if isinstance(value, dict):
                    require(json.loads(actual) == value, 'Token table interval differs')
                elif isinstance(value, (int, float)):
                    require(abs(float(actual)-value) <= 1e-12*max(1, abs(value)), 'Token table number differs')
                else:
                    require(actual == ('' if value is None else str(value)), 'Token table label differs')
    require(len(list((public/'token-figures').glob('*.png'))) == len(TOKEN_STEMS),
        'Unexpected token PNG set')
    for stem in TOKEN_STEMS:
        with Image.open(public/'token-figures'/(stem+'.png')) as im:
            require(im.width >= 2000 and im.height >= 1000, 'Low-resolution token figure')
            images[stem] = {'width': im.width, 'height': im.height}; im.verify()
        require((public/'token-figures'/(stem+'.pdf')).read_bytes().startswith(b'%PDF-'), 'Invalid token PDF')
        require(ET.parse(public/'token-figures'/(stem+'.svg')).getroot().tag.endswith('svg'), 'Invalid token SVG')
    operating = json.loads((public/'OPERATING_POINT_CONTRASTS.json').read_text())
    require(operating['source_analysis_sha256'] == digest(public/'analysis.json')
        and operating['source_sha256'] == digest('scripts/compare_risk_operating_points.py')
        and len(operating['direct_contrasts']) == 8
        and len(operating['matched_candidate_accuracy']) == 18
        and len(operating['candidate_resource_caps']) == 18, 'Operating-point report differs')
    history = json.loads((public/'TRAINING_HISTORY.json').read_text())
    require(len(history['records']) == 4, 'Training history is incomplete')
    for record in history['records']:
        require(record['allocation_record_sha256'] == digest(public.parent/record['artifact']/'FINAL_ALLOCATION.json')
            and record['solver_frozen'] and record['zone'] == 'asia-southeast1-c',
            'Training history disagrees with allocation evidence')
    require(visual_qa_confirmed, 'Inspect all ten PNGs before confirming visual QA')
    paths = [public/'AUDIT.json', public/'analysis.json', public/'IMPORT_FULL.json',
        public/'FINAL_ALLOCATION.json', public/'DEPLOYMENT_DIAGNOSTICS.json', public/'DEPLOYMENT_DIAGNOSTICS.csv']
    paths += [public/name for name in ('TOKEN_EXPERIMENTS.json', 'OPERATING_POINT_CONTRASTS.json', 'TRAINING_HISTORY.json')]
    paths += [p for folder in ('figures', 'tables', 'token-figures', 'token-tables')
        for p in sorted((public/folder).iterdir()) if p.is_file()]
    return {'status': 'passed', 'raw_files_verified': len(imported['imported_raw_sha256']),
        'actual_measurements': 16, 'questions': 64, 'numeric_csv_tables': len(list((public/'tables').glob('*.csv'))),
        'token_numeric_csv_tables': 3, 'operating_point_contrasts': 8,
        'figure_sets': len(STEMS)+len(TOKEN_STEMS),
        'png_pdf_svg_files': 3*(len(STEMS)+len(TOKEN_STEMS)), 'png_visual_qa_confirmed': True,
        'figure_dimensions': images, 'raw_results_modified': False, 'observations_invented': False,
        'source_sha256': digest(__file__), 'files': {p.relative_to(public).as_posix(): digest(p) for p in paths}}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--public', default=str(ART))
    p.add_argument('--visual-qa-confirmed', action='store_true'); a = p.parse_args()
    report = validate(a.public, a.visual_qa_confirmed)
    (Path(a.public)/'RESULTS_VALIDATION.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status', 'raw_files_verified', 'actual_measurements',
        'numeric_csv_tables', 'figure_sets', 'png_pdf_svg_files')}))
