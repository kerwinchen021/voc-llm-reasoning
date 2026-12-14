"""Check immutable study data, exported numbers and all scientific figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from scripts.advantage_design import ART, configurations
from scripts.audit_compare_study import digest, require


STEMS = (
    'all-measured-configurations', 'experiment-1-equal-accuracy',
    'experiment-2-equal-budget', 'experiment-3-joint-resources',
    'primary-contrast-intervals', 'controlled-slice-fits',
    'batch8-resource-breakdown',
)
TOKEN_STEMS = (
    'experiment-1-equal-accuracy-tokens', 'experiment-2-equal-token-budget',
    'experiment-3-token-accuracy-contours',
)


def read(path):
    return json.loads(Path(path).read_text())


def number_matches(actual, expected):
    require(abs(float(actual)-expected) <= 1e-12*max(1., abs(expected)),
            'Exported numeric value differs from analysis')


def check_rows(path, expected):
    if not expected:
        require(not path.exists(), 'Empty comparison unexpectedly exported as observations')
        return
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == len(expected), 'Comparison table has missing rows')
    for row, source in zip(rows, expected):
        require(set(row) == set(source), 'Comparison table fields differ')
        for key, value in source.items():
            actual = row[key]
            if isinstance(value, dict):
                require(json.loads(actual) == value, 'Comparison interval differs')
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                number_matches(actual, value)
            else:
                require(actual == ('' if value is None else str(value)),
                        'Comparison label differs')


def validate(public, visual_qa_confirmed=False):
    public = Path(public)
    audit, analysis, imported = (read(public/name) for name in
        ('AUDIT.json', 'analysis.json', 'IMPORT_FULL.json'))
    cells = configurations()
    n, count = audit['test']['questions'], len(cells)
    require(audit['status'] == 'passed' and not audit['raw_files_rewritten']
        and n in (64, 128, 192) and count == 22
        and analysis['status'] == 'complete' and analysis['questions'] == n
        and len(analysis['points']) == count and analysis['registered_advantage_voc']
        and analysis['bootstrap_draws'] == 10000
        and analysis['source_audit_sha256'] == digest(public/'AUDIT.json')
        and not analysis['fitted_values_used_for_advantage_metrics'],
        'Require the complete passed independent study')
    ours = {c['configuration_id'] for c in cells if c['family'] == 'advantage'}
    controls = {c['configuration_id'] for c in cells}-ours
    require(len(ours) == 8 and len(controls) == 14
        and set(analysis['groups']['Advantage VoC']) == ours
        and set(analysis['groups']['All baselines']) == controls
        and len(analysis['groups']['Matched confidence stopping']) == 3,
        'An amended candidate or fair control is missing')
    for name, sha in imported['imported_raw_sha256'].items():
        require(digest(public/'run'/name) == sha, 'Imported raw bytes changed')

    for folder, proofname, filekey in (
        ('tables', 'TABLE_PROVENANCE.json', 'files'),
        ('figures', 'FIGURE_PROVENANCE.json', 'figures'),
        ('token-tables', 'TOKEN_PROVENANCE.json', 'files'),
        ('token-figures', 'TOKEN_FIGURE_PROVENANCE.json', 'files'),
    ):
        proof = read(public/folder/proofname)
        require(proof['source_analysis_sha256'] == digest(public/'analysis.json'),
                'An export uses another analysis')
        for name, sha in proof[filekey].items():
            require(digest(public/folder/name) == sha, 'Exported artifact bytes changed')
        if folder == 'tables':
            require(proof['source_audit_sha256'] == digest(public/'AUDIT.json')
                and proof['source_sha256'] == digest('scripts/export_joint_v2_tables.py')
                and proof['candidate_policy_count'] == 8
                and proof['baseline_policy_count'] == 14,
                'Table provenance or comparison scope changed')
        if folder == 'figures':
            require(proof['source_sha256'] == digest('scripts/plot_joint_v2.py')
                and proof['measurements'] == count
                and not proof['new_observations_invented'], 'Figure provenance changed')
        if folder == 'token-figures':
            require(proof['source_token_report_sha256'] == digest(public/'TOKEN_EXPERIMENTS.json')
                and proof['source_sha256'] == digest('scripts/plot_advantage_tokens.py')
                and proof['actual_measurements'] == count and proof['backbones'] == 1
                and not proof['observations_added'], 'Token figure provenance changed')
    with (public/'figures/measurements.csv').open() as handle:
        points = list(csv.DictReader(handle))
    require(len(points) == len({r['configuration_id'] for r in points}) == count,
            'Measured table lost registered configurations')
    for row, expected in zip(points, analysis['points']):
        require(row['configuration_id'] == expected['configuration_id'], 'Measurement order changed')
        for key, value in expected.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number_matches(row[key], value)

    diagnostic = read(public/'DEPLOYMENT_DIAGNOSTICS.json')
    require(diagnostic['audit_sha256'] == digest(public/'AUDIT.json')
        and diagnostic['source_sha256'] == digest('scripts/diagnose_advantage.py')
        and diagnostic['questions'] == n
        and {r['configuration_id'] for r in diagnostic['configurations']} == ours | controls,
        'Resource decomposition provenance changed')
    by_id = {p['configuration_id']: p for p in analysis['points']}
    for row in diagnostic['configurations']:
        p = by_id[row['configuration_id']]
        require(abs(sum(row['gpu_usd_per_1000_components'].values())-1000*p['gpu_usd_per_query']) < 1e-12
            and abs(sum(row['mean_latency_seconds_components'].values())-p['request_latency_mean_seconds']) < 1e-8,
            'Components do not conserve measured resources')

    token = read(public/'TOKEN_EXPERIMENTS.json')
    require(token['status'] == 'complete' and token['questions'] == n
        and token['backbones'] == 1 and token['configurations'] == count
        and set(token['candidate_ids']) == ours and set(token['baseline_ids']) == controls
        and token['source_analysis_sha256'] == digest(public/'analysis.json')
        and token['source_sha256'] == digest('scripts/analyze_advantage_tokens.py'),
        'Token-controlled comparisons changed')
    for name, key in (
        ('equal-accuracy', 'equal_accuracy'), ('equal-token-budget', 'equal_token_budget'),
        ('measured-equal-accuracy-pairs', 'all_measured_equal_accuracy_pairs'),
    ):
        check_rows(public/'token-tables'/(name+'.csv'), token[key])

    operating = read(public/'OPERATING_POINT_CONTRASTS.json')
    require(operating['source_analysis_sha256'] == digest(public/'analysis.json')
        and operating['source_sha256'] == digest('scripts/compare_advantage_operating_points.py')
        and operating['questions'] == n and operating['candidate_count'] == 8
        and operating['baseline_count'] == 14
        and len(operating['direct_contrasts']) == 24
        and len(operating['matched_candidate_accuracy']) == 24
        and len(operating['candidate_resource_caps']) == 24,
        'Not all registered operating-point comparisons are present')
    operating_proof = read(public/'operating-tables/PROVENANCE.json')
    require(operating_proof['source_analysis_sha256'] == digest(public/'analysis.json')
        and operating_proof['source_sha256'] == digest('scripts/compare_advantage_operating_points.py'),
        'Operating-point export provenance changed')
    for name in ('direct_contrasts', 'matched_candidate_accuracy', 'candidate_resource_caps'):
        path = public/'operating-tables'/(name+'.csv')
        require(digest(path) == operating_proof['files'][path.name], 'Operating CSV bytes changed')
        check_rows(path, operating[name])
    history = read(public/'TRAINING_HISTORY.json')
    require(history['source_sha256'] == digest('scripts/build_advantage_training_history.py')
        and len(history['records']) == 5, 'Training-location history is incomplete')
    for record in history['records']:
        require(record['allocation_record_sha256'] == digest(public.parent/record['artifact']/'FINAL_ALLOCATION.json')
            and record['solver_frozen'] and record['zone'] == 'asia-southeast1-c',
            'Training history disagrees with provider allocation evidence')

    images = {}
    for folder, stems in (('figures', STEMS), ('token-figures', TOKEN_STEMS)):
        require({p.stem for p in (public/folder).glob('*.png')} == set(stems),
                'Unexpected or missing scientific PNG')
        for stem in stems:
            with Image.open(public/folder/(stem+'.png')) as im:
                require(im.width >= 2000 and im.height >= 1000, 'Low-resolution figure')
                images[folder+'/'+stem] = {'width': im.width, 'height': im.height}
                im.verify()
            require((public/folder/(stem+'.pdf')).read_bytes().startswith(b'%PDF-'),
                    'Invalid scientific PDF companion')
            require(ET.parse(public/folder/(stem+'.svg')).getroot().tag.endswith('svg'),
                    'Invalid scientific SVG companion')
    require(visual_qa_confirmed, 'Inspect all ten PNG figures before confirming visual QA')
    paths = [public/name for name in ('AUDIT.json', 'analysis.json', 'IMPORT_FULL.json',
        'FINAL_ALLOCATION.json', 'DEPLOYMENT_DIAGNOSTICS.json', 'DEPLOYMENT_DIAGNOSTICS.csv',
        'TOKEN_EXPERIMENTS.json', 'OPERATING_POINT_CONTRASTS.json', 'TRAINING_HISTORY.json')]
    paths += [p for folder in ('figures', 'tables', 'token-figures', 'token-tables', 'operating-tables')
        for p in sorted((public/folder).iterdir()) if p.is_file()]
    return dict(status='passed', source_sha256=digest(__file__),
        raw_files_verified=len(imported['imported_raw_sha256']), actual_measurements=count,
        questions=n, candidate_policy_count=8, baseline_policy_count=14,
        numeric_csv_tables=len(list((public/'tables').glob('*.csv'))),
        token_numeric_csv_tables=len(list((public/'token-tables').glob('*.csv'))),
        operating_point_direct_contrasts=24,
        figure_sets=len(images), png_pdf_svg_files=3*len(images),
        png_visual_qa_confirmed=True, figure_dimensions=images,
        raw_results_modified=False, observations_invented=False,
        files={p.relative_to(public).as_posix(): digest(p) for p in paths})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--public', default=str(ART))
    parser.add_argument('--visual-qa-confirmed', action='store_true')
    args = parser.parse_args()
    report = validate(args.public, args.visual_qa_confirmed)
    (Path(args.public)/'RESULTS_VALIDATION.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status', 'questions', 'actual_measurements',
        'raw_files_verified', 'figure_sets', 'png_pdf_svg_files')}))
