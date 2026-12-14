import json
from pathlib import Path
import tempfile
import unittest

from scripts.recover_budget_trial import ordered_keys, prior_index, records
from scripts.assemble_recovered_budget import COPIED, materialize
from scripts.audit_compare_study import digest
from voc_controller.state import State


class BudgetRecoveryTests(unittest.TestCase):
    def fixture(self,root,items,rows,tail=b''):
        root.mkdir()
        for name,values in [('states',items),('rollouts',rows)]:
            (root/(name+'.jsonl')).write_bytes(b''.join((json.dumps(r)+'\n').encode() for r in values)+
                                             (tail if name=='rollouts' else b''))
        (root/'errors.jsonl').write_bytes(b'');(root/'manifest.json').write_text('{}')
        return root

    def item(self,index):
        state=State(f'q{index}',f'Question {index}',(1,2),(3,)*256,'reasoning','length',5632,42,.1,.11)
        return {'state_id':state.id,'state':state.to_dict(),'available_budgets':[0,128,512,1536],
                'policies':{},'fixture_only':False}

    def row(self,item,budget=0,repeat=0,correct='DO-NOT-USE'):
        return {'state_id':item['state_id'],'problem_id':item['state']['problem_id'],
                'budget':budget,'repeat':repeat,'correct':correct,'answer':'OPAQUE-ANSWER',
                'status':'ok','cost':{'complete':True}}

    def test_preserves_partial_question_prefix_and_exact_bytes_without_scoring(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);items=[self.item(0),self.item(1)]
            first=self.fixture(root/'original',items,[self.row(items[0])],b'{"cut":')
            second=self.fixture(root/'recovery',items,[self.row(items[0],128),self.row(items[1],1536)])
            saved,states,rows,raw,sources=prior_index([first,second],['q0','q1'])
            self.assertEqual(saved,json.loads(json.dumps(items)))
            self.assertEqual(b''.join(states[i['state_id']] for i in saved),(first/'states.jsonl').read_bytes())
            self.assertEqual(raw[(items[0]['state_id'],0,0)],(first/'rollouts.jsonl').read_bytes()[:-7])
            self.assertEqual(sources[0]['partial_rollout_tail_bytes'],7)
            self.assertEqual(ordered_keys(items)[8],(items[1]['state_id'],128,0))
            self.assertEqual(len(ordered_keys(items)),16)
            self.assertEqual(rows[(items[0]['state_id'],0,0)]['correct'],'DO-NOT-USE')

    def test_rejects_duplicate_pairs_changed_prefixes_failed_rows_and_wrong_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);item=self.item(0)
            a=self.fixture(root/'a',[item],[self.row(item)])
            b=self.fixture(root/'b',[item],[self.row(item)])
            with self.assertRaisesRegex(ValueError,'Duplicate prior intervention'):prior_index([a,b],['q0'])
            (b/'rollouts.jsonl').write_bytes(b'')
            changed={**item,'policies':{'changed':True}}
            (b/'states.jsonl').write_text(json.dumps(changed)+'\n')
            with self.assertRaisesRegex(ValueError,'prefix bytes changed'):prior_index([a,b],['q0'])
            row=self.row(item);row['status']='runtime_error'
            (a/'rollouts.jsonl').write_text(json.dumps(row)+'\n')
            with self.assertRaisesRegex(ValueError,'Failed prior observation'):prior_index([a],['q0'])
            with self.assertRaisesRegex(ValueError,'frozen question order'):prior_index([a],['q9'])

    def test_unterminated_record_is_preserved_as_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'rows';path.write_bytes(b'{"a":1}\n{"a":2}')
            complete,tail=records(path)
            self.assertEqual(complete,[({'a':1},b'{"a":1}\n')]);self.assertEqual(tail,b'{"a":2}')

    def test_assembly_requires_full_coverage_and_keeps_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);origin=root/'origin';origin.mkdir();items=[self.item(0),self.item(1)]
            keys=ordered_keys(items);by_id={i['state_id']:i for i in items}
            rows=[self.row(by_id[sid],b,r) for sid,b,r in keys]
            evaluation=self.fixture(origin/'evaluation',items,rows[:11])
            original={'status':'running','wall_s':10.,'git_commit':'a'*40,'model':{'frozen':'model'},
                      'source_sha256':'frozen-core','dataset':{'ids':['q0','q1']}}
            (evaluation/'manifest.json').write_text(json.dumps(original))
            for name in COPIED:(origin/name).write_text('{}')
            plan={'planned_ids_before_seed42_shuffle':['q1','q0'],'test_questions':2,
                  'models':{'controller.json':digest(origin/'controller.json'),
                            'budget-blind.json':digest(origin/'budget-blind.json')}}
            (origin/'frozen-evaluation-plan.json').write_text(json.dumps(plan))
            (origin/'training100').mkdir();(origin/'training100/marker').write_text('training-only')
            segment=self.fixture(root/'segment',items,rows[11:])
            manifest={'purpose':'budget_recovery_segment','fixture_only':False,'status':'complete',
                'original_plan_sha256':digest(origin/'frozen-evaluation-plan.json'),'model':original['model'],
                'source_sha256':'frozen-core','frozen_controller_sha256':plan['models']['controller.json'],
                'frozen_blind_sha256':plan['models']['budget-blind.json'],'rollout_errors':0,
                'checkpoint_errors':0,'wall_s':5.,'recovery_commit':'b'*40,'recovery_source_sha256':'source'}
            (segment/'manifest.json').write_text(json.dumps(manifest))
            prior_bytes=(evaluation/'rollouts.jsonl').read_bytes()
            report=materialize(origin,[segment],root/'merged',12.)
            self.assertEqual(report['rollouts'],16);self.assertEqual(report['planning_wall_s_upper'],17.)
            self.assertTrue((root/'merged/evaluation/rollouts.jsonl').read_bytes().startswith(prior_bytes))
            self.assertEqual((evaluation/'rollouts.jsonl').read_bytes(),prior_bytes)
            self.assertFalse((root/'merged/exit_code.txt').exists())
            self.assertFalse((origin/'completed.json').exists())
            (segment/'rollouts.jsonl').write_bytes(b'')
            with self.assertRaisesRegex(ValueError,'Incomplete frozen primary coverage'):
                materialize(origin,[segment],root/'incomplete',12.)


if __name__=='__main__':unittest.main()
