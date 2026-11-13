import itertools,unittest
import numpy as np
import torch
from scripts.batch_tail_cost import TAIL_FIELDS,TARGETS
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.lora_value_controller import LoRALinear
from scripts.paired_repair_features import switch_adapter
from scripts.paired_repair_design import guard
from scripts.paired_repair_plan import plan
from scripts.paired_repair_lora import LONG_ACTIONS
from scripts.run_paired_repair_cloud import resumed_seconds
from voc_controller.state import State


class RepairExecutionTests(unittest.TestCase):
    def test_cached_adapters_switch_back_exactly_without_changing_base(self):
        torch.manual_seed(27);base=torch.nn.Linear(5,4,bias=False);original=base.weight.detach().clone()
        net=torch.nn.Sequential(LoRALinear(base,2,4.,0.)).eval();net.requires_grad_(False);parameters=dict(net.named_parameters())
        first={k:v.detach().clone() for k,v in parameters.items() if '.lora_' in k};second={k:v.clone() for k,v in first.items()}
        second['0.lora_B'].fill_(.2);x=torch.randn(3,5);a=net(x).detach().clone()
        switch_adapter(parameters,second);self.assertFalse(torch.equal(net(x),a));switch_adapter(parameters,first)
        self.assertTrue(torch.equal(net(x),a));self.assertTrue(torch.equal(base.weight,original))
        with self.assertRaisesRegex(ValueError,'non-adapter'):switch_adapter(parameters,{'0.base.weight':torch.ones_like(base.weight)})
        self.assertTrue(torch.equal(base.weight,original))

    def test_closed_budget_is_carried_and_never_reset(self):
        for prior in (70.4,73.,75.5,76.2):
            for hourly in (1.,1.1):
                r=guard(prior,hourly);self.assertLessEqual(r['worst_cumulative_planning_usd'],80)
                self.assertEqual(r['prior_closed_planning_usd'],prior);self.assertFalse(r['allowance_reset'])
                self.assertEqual(r['provider_seconds_limit']-r['guest_seconds_limit'],600)
        with self.assertRaisesRegex(ValueError,'remaining'):guard(79.)

    def test_resumed_interval_is_charged_even_if_start_response_was_lost(self):
        previous='2026-11-13T09:30:00+00:00'
        after=dict(status='TERMINATED',lastStartTimestamp='2026-11-13T09:40:00.500000+00:00',lastStopTimestamp='2026-11-13T09:45:00.700000+00:00')
        self.assertEqual(resumed_seconds(after,previous),301)
        old={**after,'lastStartTimestamp':'2026-11-13T06:20:00+00:00','lastStopTimestamp':previous}
        self.assertEqual(resumed_seconds(old,previous),0)
        with self.assertRaisesRegex(ValueError,'final stop'):resumed_seconds({**after,'status':'RUNNING'},previous)

    def test_joint_four_action_search_matches_an_independent_exhaustive_score(self):
        states=[State(p,'math',(1,),(2,3),'calculate','length',5632,42,0.,0.) for p in ('q1','q2')]
        tokens=[[100,200,400,1000],[100,250,500,1200]];gains=[[0,.1,.2,.6],[0,.08,.15,.25]];values=[]
        for ts,gs in zip(tokens,gains):
            rows={a:dict(action_tokens=1.,submitted_tokens=1.,inference_calls=1.,tool_calls=0.,gain_over_stop=0.,probability=.3) for a in ACTION_IDS}
            for a,t,g in zip(LONG_ACTIONS,ts,gs):rows[a].update(action_tokens=t,gain_over_stop=g,probability=.3+g)
            values.append(rows)
        wall=np.zeros(len(TAIL_FIELDS));lat=wall.copy();wall[0]=lat[0]=2.;wall[2]=lat[1]=10.24
        physical=dict(schema='batch_tail_cost_v1',feature_family='tail',feature_fields=list(TAIL_FIELDS),heads={TARGETS[0]:wall.tolist(),TARGETS[1]:lat.tolist()})
        cost=dict(point=physical,token_tail={a:dict(ratio=1.,additive=0.) for a in ACTION_IDS},residual_margin_seconds=[0.,0.])
        price=.2;aa,_,meta=plan(values,states,cost,price,'joint',1.,.1,LONG_ACTIONS)
        scored=[]
        for choices in itertools.product(range(4),repeat=2):
            t=[tokens[i][j] for i,j in enumerate(choices)];g=np.mean([gains[i][j] for i,j in enumerate(choices)])
            w=2+max(t)/100+1.2;l=2+np.mean(t)/100+1.2
            normalization=(w/8.+l/7.5+(2+np.mean(t))/(2+450))/3
            scored.append((g-price*normalization,choices))
        expected=max(scored)[1];self.assertEqual(aa,[LONG_ACTIONS[j] for j in expected]);self.assertEqual(meta['candidate_plans'],16)
        self.assertFalse(meta['fallback'])


if __name__=='__main__':unittest.main()
