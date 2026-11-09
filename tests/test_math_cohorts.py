import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from scripts.report_math500 import baseline_rows, policy_rows
from scripts.report_math500_cohorts import cohort_tables, report
from voc_baseline.inference import derived_seed
from voc_controller.compare import summarize
from voc_controller.state import State


class MathCohortTests(unittest.TestCase):
    def test_saved_order_question_weighting_overhead_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, comparison, pilot = [root / name for name in ('base', 'comparison', 'pilot')]
            for directory in (base, comparison, pilot):
                directory.mkdir()
            ids = [f'q{i}' for i in range(50)]
            config = dict(data=dict(source='math500', split='test', partition='all'),
                          purpose='evaluation', backend='hf', reasoning_budgets=[256, 768], seeds=[42],
                          answer_budget=4096, sampling={})
            model = dict(model_id='test', resolved_revision='test', chat_template_sha256='test',
                         device='mps', dtype='float16', versions={})
            shared = dict(status='complete', dataset=dict(ids=ids, selection_seed=42, resolved_revision='data'),
                          versions={'math-verify': 'test'}, model=model, prompt_template='test')
            baseline = dict(shared, config=config)
            cmp = dict(shared, purpose='compare', run_config=config, graders=['math'], fixture_only=False,
                       settings=dict(repeats=2, step_tokens=512, actions=['STOP','CONTINUE']),
                       frozen_models={'SelfAssess': {'family':'single_call_self_assessment'}})
            def write_json(directory, name, value):
                (directory / name).write_text(json.dumps(value))
            def write_lines(directory, name, rows):
                (directory / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))
            write_json(base, 'manifest.json', baseline)
            write_json(pilot, 'manifest.json', dict(baseline, dataset=dict(shared['dataset'], ids=ids[:10])))
            write_json(comparison, 'manifest.json', cmp)
            base_rows, states, rollouts = [], [], []
            for i, q in enumerate(ids):
                for budget in config['reasoning_budgets']:
                    base_rows.append(dict(problem_id=q, seed=42, reasoning_budget=budget, fixture_only=False,
                                          grader='math', correct=i < 8, status='ok',
                                          cost=dict(complete=True, generated_tokens=budget, solver_s=5.0)))
                state = State(q, q, (0,), (2,), 'work', 'length', 4608, 42, 1.0, 1.0)
                choices = {'SelfAssess': dict(action='STOP', controller_s=2.0,
                                              overhead={'generated_tokens':4}, predictions={})}
                states.append(dict(state_id=state.id, state=asdict(state), eligible=['STOP','CONTINUE'],
                                   eligibility_s=0.5, policies=choices))
                for repeat in range(2):
                    for action in ('STOP','CONTINUE'):
                        rollouts.append(dict(state_id=state.id, problem_id=q, action=action, repeat=repeat,
                                             seed=derived_seed(42,state.id,f'rollout:{repeat}'), status='ok',
                                             answer=None, verification=None, correct=(repeat == 0 or i >= 10),
                                             cost=dict(complete=True, generated_tokens=16, input_tokens_submitted=2,
                                                       solver_s=3.0, tool_calls=0, tool_s=0.0)))
            write_lines(base,'records.jsonl',reversed(base_rows))
            write_lines(pilot,'records.jsonl',[r for r in base_rows if r['problem_id'] in ids[:10]])
            write_lines(comparison,'states.jsonl',reversed(states))
            write_lines(comparison,'rollouts.jsonl',reversed(rollouts))
            write_lines(comparison,'errors.jsonl',[])
            summarize(comparison, bootstrap_samples=2)
            methods = baseline_rows(base,baseline,set(ids)) + policy_rows(comparison,cmp,set(ids))
            methods_path = root / 'methods.csv'
            with methods_path.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(methods[0]))
                writer.writeheader()
                writer.writerows(methods)
            id_path = root / 'selected.txt'
            id_path.write_text('\n'.join(ids) + '\n')
            report(base, comparison, pilot, id_path, methods_path, root / 'out')
            with (root/'out'/'per_question.csv').open() as f:
                details = [r for r in csv.DictReader(f) if r['method']=='SelfAssess']
            self.assertEqual([r['problem_id'] for r in details], ids)
            self.assertEqual(set(r['cohort'] for r in details[:10]), {'pilot10'})
            self.assertEqual(set(r['cohort'] for r in details[10:]), {'additional40'})
            with (root/'out'/'cohorts.csv').open() as f:
                cohorts = {(r['method'],r['cohort']):r for r in csv.DictReader(f)}
            meta = cohorts['SelfAssess','pooled50']
            self.assertEqual((meta['questions'],meta['scored_outcomes'],meta['correct_outcomes']),('50','100','90'))
            self.assertEqual(float(meta['accuracy']),.9)
            self.assertEqual(float(meta['mean_generated_tokens']), 1+16+4)
            self.assertEqual(float(meta['mean_solver_seconds']), 1+3+.5+2)
            self.assertEqual(float(cohorts['SelfAssess','pilot10']['accuracy']),.5)
            self.assertEqual(float(cohorts['SelfAssess','additional40']['accuracy']),1.0)
            self.assertEqual(cohorts['CoT 256','pooled50']['scored_outcomes'],'50')
            self.assertEqual(cohorts['CoT 256','pilot10']['correct_outcomes'],'8')
            with self.assertRaisesRegex(ValueError,'seed-ordered'):
                cohort_tables(base,comparison,pilot,list(reversed(ids)))
            methods_path.write_text(methods_path.read_text().replace('CoT 256','CoT changed'))
            with self.assertRaisesRegex(ValueError,'Methods do not match'):
                report(base, comparison, pilot, id_path, methods_path, root / 'invalid')
            self.assertFalse((root/'invalid').exists())
