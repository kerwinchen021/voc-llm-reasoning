import unittest
import copy
import json
from pathlib import Path
import tempfile

from scripts.analyze_budget_trial import PRIMARY,SECONDARY,analyze,secondary_overlay
from scripts.budget_trial import choices
from scripts.diagnose_budget_values import diagnose
from scripts.audit_compare_study import digest
from scripts.profile_full_budget import secondary_choices
from scripts.train_full_budget import validation_folds
from tests.test_budget_sweep import toy_model
from voc_controller.state import State


class FullBudgetSelectionTests(unittest.TestCase):
    def test_old_questions_are_fit_only_and_new_questions_are_held_out_once(self):
        items=[{'question_key':str(i)} for i in range(14)]
        folds=validation_folds(items,4)
        held=[i for fold in folds for i in fold]
        self.assertEqual(sorted(held),list(range(4,14)))
        self.assertEqual(len(held),len(set(held)))
        for fold in folds:
            self.assertTrue(set(range(4))<=set(range(14))-set(fold))
        with self.assertRaisesRegex(ValueError,'unique'):
            validation_folds([{'question_key':'same'}]*14,4)

    def test_secondary_grid_preserves_caps_without_replacing_primary_names(self):
        aware=toy_model();blind=toy_model()
        state=State('test','Unseen question',(1,2),(3,)*256,'reasoning','length',5632,42,0.,0.)
        selected=secondary_choices(aware,blind,state,[0,128,512,1536])
        self.assertEqual(len(selected),52)
        self.assertEqual(sum(n.startswith('FullBudgetVoC_') for n in selected),24)
        self.assertEqual(sum(n.startswith('FullBudgetBlind_') for n in selected),24)
        self.assertEqual(sum(n.startswith('FullBudgetConfidence_') for n in selected),4)
        for name,p in selected.items():
            self.assertLessEqual(p['budget'],p['cap']);self.assertGreaterEqual(p['controller_s'],0.)
        stopped=secondary_choices(aware,blind,state,[0])
        self.assertTrue(all(p['budget']==0 for p in stopped.values()))

    def test_overlay_is_read_only_and_rejects_tampering_or_reordered_prefixes(self):
        model=toy_model();items=[];rows=[]
        for i in range(2):
            state=State(str(i),'Question '+str(i),(1,2),(3,)*256,'reasoning','length',5632,42,0.,0.)
            items.append({'state_id':state.id,'state':state.to_dict(),
                          'policies':{'Fixed_0':{'budget':0,'controller_s':0.}}})
            rows.append({'state_id':state.id,'problem_id':state.problem_id,'fixture_only':False,
                         'policies':secondary_choices(model,model,state,[0,128,512,1536])})
        original=copy.deepcopy(items)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'evaluation').mkdir();(root/'secondary-full-budget').mkdir()
            paths={'states':root/'evaluation/states.jsonl','choices':root/'secondary-full-budget/choices.jsonl',
                   'profile_manifest':root/'secondary-full-budget/manifest.json','parent_plan':root/'frozen-evaluation-plan.json'}
            paths['states'].write_text(''.join(json.dumps(i)+'\n' for i in items))
            paths['choices'].write_text(''.join(json.dumps(r)+'\n' for r in rows))
            paths['profile_manifest'].write_text(json.dumps({'model_sha256':{'aware':'sealed','blind':'sealed-blind'}}))
            paths['parent_plan'].write_text(json.dumps({'test_questions':2,'role':'test-fixture-only'}))
            proof={'status':'passed','B_or_C_outcome_files_read':False,'raw_files_rewritten':False,
                   'timing_scope':'same_vm_cpu_dispatch_replay','questions':2,'saved_decisions_reproduced':104,
                   'models_sha256':{'aware':'sealed','blind':'sealed-blind'},'parent_role':'test-fixture-only',
                   'model_seal_commit':'frozen-model','choice_seal_commit':'frozen-choices'}
            audit=root/'AUDIT.json'
            def seal():
                proof['input_sha256']={n:digest(p) for n,p in paths.items()};audit.write_text(json.dumps(proof))
            seal();merged,metadata=secondary_overlay(root,audit,items)
            self.assertEqual(items,original);self.assertEqual(len(merged[0]['policies']),53)
            self.assertEqual(metadata['model_seal_commit'],'frozen-model')
            # Exercise paired secondary analysis on synthetic unit-test data only.
            # Every outcome/cost is shared with its original policy counterpart.
            for item in items:
                item['policies']=choices(model,State.from_dict(item['state']),[0,128,512,1536],model)
            paths['states'].write_text(''.join(json.dumps(i)+'\n' for i in items));seal()
            outcomes=[]
            for item in items:
                for budget in (0,128,512,1536):
                    for repeat in (0,1):
                        outcomes.append({'state_id':item['state_id'],'budget':budget,'repeat':repeat,
                            'correct':bool(repeat),'cost':{'generated_tokens':budget+100,
                            'solver_s':1.+budget/100,'input_tokens_submitted':10}})
            rollouts=root/'evaluation/rollouts.jsonl'
            rollouts.write_text(''.join(json.dumps(r)+'\n' for r in outcomes))
            base=root/'BASE_AUDIT.json';base.write_text(json.dumps({'status':'passed','raw_files_rewritten':False,
                'test':{'sha256':{'states.jsonl':digest(paths['states']),'rollouts.jsonl':digest(rollouts)}},
                'test_role':'unit-test-fixture-only','pre_unblinding_commit':'unit-test-only'}))
            primary_report,_=analyze(root,base,samples=50)
            report,_=analyze(root,base,samples=50,secondary_audit_path=audit)
            self.assertEqual(report['policy_count'],108);self.assertFalse(report['primary_endpoint'])
            self.assertFalse(any(c['primary'] for c in report['contrasts']))
            self.assertEqual([(c['policy'],c['reference']) for c in report['contrasts'] if c['prespecified_secondary']],
                             [(SECONDARY,PRIMARY)])
            for point in primary_report['points']:
                paired=next(p for p in report['points'] if p['name']==point['name'])
                self.assertEqual(point,paired)
            diagnostic=diagnose(root,base,samples=50,secondary_audit_path=audit)
            self.assertEqual(diagnostic['diagnosed_policy'],SECONDARY)
            self.assertEqual(diagnostic['primary_policy'],PRIMARY)
            self.assertTrue(diagnostic['secondary_diagnostic'])
            self.assertIn('difference_vs_prespecified_secondary',diagnostic['oracle']['leave_one_repeat_out_utility'])
            paths['choices'].write_text(''.join(json.dumps(r)+'\n' for r in reversed(rows)))
            with self.assertRaisesRegex(ValueError,'data changed'):secondary_overlay(root,audit,items)
            seal()
            with self.assertRaisesRegex(ValueError,'order/identity'):secondary_overlay(root,audit,items)


if __name__=='__main__':unittest.main()
