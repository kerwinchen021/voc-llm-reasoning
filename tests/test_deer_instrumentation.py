import io
from types import SimpleNamespace as NS
import unittest

from scripts.deer_upstream import TracedEngine,phase_of,summarize_tokens,verified_source,final_answers
from voc_baseline.grading import grade_answer


class RecordingEngine:
    def __init__(self):self.parameters=None;self.calls=0
    def generate(self,prompts,parameters,**kwargs):
        self.parameters=parameters;self.calls+=1
        return [NS(prompt_token_ids=list(p.encode()),outputs=[NS(token_ids=[1,2,3],text="result",
                   finish_reason="stop",stop_reason=None,logprobs=None)]) for p in prompts]


def params(phase):
    return NS(logprobs=1 if phase=="trial_answer" else None,
              stop=["</think>"] if phase!="final_answer" else ["eos"],
              max_tokens=20 if phase=="trial_answer" else 6000,
              temperature=1.,top_p=1.,top_k=-1,seed=None,include_stop_str_in_output=False)


class DeerInstrumentationTests(unittest.TestCase):
    def setUp(self):
        self.engine=RecordingEngine()
        self.backend=NS(fixture_only=False,engine=self.engine,context_limit=8192,
                        sampling=NS(temperature=.6,top_p=.95,top_k=20),
                        tokenizer=NS(encode=lambda s,**kwargs:list(s.encode())))
        self.tokenizer=NS(initial_prompts={"prompt-A:":"A","prompt-B:":"B"})
        self.trace=TracedEngine(self.backend,self.tokenizer,io.StringIO(),"matched",0,float("inf"))
        # An in-memory stream does not have an fsync-compatible file descriptor.
        self.trace.stream=__import__("tempfile").TemporaryFile(mode="w+")
        self.addCleanup(self.trace.stream.close)

    def test_pinned_source_is_unchanged(self):
        self.assertFalse(verified_source()["source_modified"])

    def test_trial_defaults_retained_but_final_allowance_matched(self):
        trial=params("trial_answer");final=params("final_answer")
        self.trace.generate(["prompt-A:state","prompt-B:state"],[trial,final])
        a,b=self.engine.parameters
        self.assertEqual((a.max_tokens,a.temperature,a.top_p,a.top_k),(20,1.,1.,-1))
        self.assertEqual((b.max_tokens,b.temperature,b.top_p,b.top_k),(4096,.6,.95,20))
        self.assertIsNone(trial.seed)
        self.assertNotEqual(a.seed,b.seed)
        self.assertEqual([r["id"] for r in self.trace.records],["A","B"])

    def test_discarded_trials_are_in_full_output_cost(self):
        records=[dict(id="A",phase=p,input_ids=[1]*4,output_ids=[1]*n,finish_reason="length")
                 for p,n in (("reasoning",128),("trial_answer",20),("trial_answer",15),("final_answer",80))]
        costs,warmup=summarize_tokens(records,["A"])
        self.assertEqual(costs["A"]["full_generated_tokens"],243)
        self.assertEqual(costs["A"]["input_tokens"],16)
        self.assertTrue(costs["A"]["final_truncated"])
        self.assertEqual(warmup,0)

    def test_deadline_and_unattributed_requests_never_reach_engine(self):
        self.trace.deadline=0
        with self.assertRaisesRegex(ValueError,"deadline"):
            self.trace.generate(["prompt-A:state"],params("final_answer"))
        self.trace.deadline=float("inf")
        with self.assertRaisesRegex(ValueError,"attribute"):
            self.trace.generate(["unknown prompt"],params("final_answer"))
        self.assertEqual(self.engine.calls,0)

    def test_attribution_does_not_depend_on_batch_position(self):
        self.trace.generate(["prompt-B:state","prompt-A:state"],[params("trial_answer")]*2)
        self.assertEqual([r["id"] for r in self.trace.records],["B","A"])
        self.assertEqual(phase_of(params("reasoning")),"reasoning")

    def test_grader_cannot_credit_discarded_probe_or_reasoning_answer(self):
        records=[dict(id="A",phase=p,output_text=t) for p,t in
                 (("reasoning",r"Maybe \\boxed{42}"),("trial_answer",r"\\boxed{42}"),
                  ("final_answer",r"\\boxed{9}"))]
        answers=final_answers(records,["A","B"])
        self.assertFalse(grade_answer(answers["A"],"42","numeric_v2").correct)
        self.assertEqual(answers["B"],"")
        with self.assertRaisesRegex(ValueError,"answer-forcing"):
            final_answers(records+[records[-1]],["A"])


if __name__=="__main__":unittest.main()
