import json
import unittest

from scripts.measure_quality_speed import cell, decide
from scripts.quality_speed_design import BANK, MODEL, choose
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


class QualitySpeedTests(unittest.TestCase):
    def setUp(self):
        self.model=json.loads(MODEL.read_text())
        self.state=State('train:example','How many?',(1,2),(3,4),'2 + 2 = 4','length',5632,42,0.)

    def test_only_short_or_anchor_and_fixed_comparator_ignores_head(self):
        self.assertEqual(choose(self.state,'Fixed384',None),(384,None))
        for threshold,expected in ((-1.,384),(1.,256)):
            model={**self.model,'risk_cutoff':threshold}
            for profile in ('graph','eager'):
                actions,budgets,_,_,meta=decide(cell(profile,'QualityVoC'),[self.state],None,model,0.,0.)
                self.assertEqual((actions,budgets),(['CONTINUE'+str(expected)],[expected]))
                self.assertGreaterEqual(meta['risk'][0],0.)
                self.assertLessEqual(meta['risk'][0],1.)
        ended=State.from_dict({**self.state.to_dict(),'finish_reason':'think_end'})
        self.assertEqual(choose(ended,'QualityVoC',self.model),(0,None))

    def test_registered_subjects_are_disjoint_from_fitting_and_preserved_test_bank(self):
        bank=read_jsonl(BANK/'fresh128.jsonl')
        ids={r['id'] for r in bank}
        self.assertEqual(len(ids),128)
        self.assertTrue(all(i.startswith('gsm8k:train:') for i in ids))
        self.assertFalse(ids.intersection(self.model['training_ids']))
        from scripts.token004_design import COHORT
        for name in ('cal64','dev64','test512'):
            old=read_jsonl(COHORT/(name+'.jsonl'))
            self.assertFalse({r['question'].strip() for r in bank}&{r['question'].strip() for r in old})

    def test_stable_waves_keep_ids_budgets_and_seeds_when_a_request_ends_early(self):
        from scripts.stable_quality_speed import waves
        from voc_baseline.inference import Generation,derived_seed
        from voc_baseline.data import Problem
        class Serving:
            def __init__(self): self.calls=[]
            def prepare(self,text): return [int(text)]
            def finalization_suffix(self,state): return [99]
            def generate_many(self,requests):
                self.calls.append(requests)
                if len(self.calls)==1:
                    return [Generation([5],'partial','length',.01),Generation([7],'done','think_end',.01)]
                if len(self.calls)==2:
                    return [Generation([8],'abort','eos',.01)]
                return [Generation([9],'1','eos',.01)]
        server=Serving();problems=[Problem(str(i),str(i),'1','numeric_v2') for i in (1,2)]
        b=waves(server,problems,'Fixed384',None)
        self.assertEqual([q['status'] for q in b['queries']],['premature_eos','ok'])
        self.assertEqual([q['full_generated_tokens'] for q in b['queries']],[2,2])
        self.assertEqual([r[0] for r in server.calls[0]],[[1],[2]])
        self.assertEqual(server.calls[1][0][0],[1,5])
        final=server.calls[2][0]
        self.assertEqual(final[0],[2,7,99]);self.assertEqual(final[1],4096)
        self.assertEqual(final[2],derived_seed(b['queries'][1]['seed'],b['queries'][1]['state_id'],'answer'))


if __name__=='__main__':
    unittest.main()
