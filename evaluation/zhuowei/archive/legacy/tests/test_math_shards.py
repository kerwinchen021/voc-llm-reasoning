"""CPU regression tests for the sealed selection and native aggregate."""

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import voc_baseline
from scripts.merge_math500_shards import merge
from scripts.report_math500 import report
from scripts.run_math500_shard import IDS_SHA256, select
from voc_baseline import runner
from voc_baseline.config import load_config
from voc_baseline.data import Problem
from voc_baseline.inference import FixtureBackend, Generation
from voc_controller import pipeline
from voc_controller.compare import compare


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("math_verify", "numpy", "matplotlib")),
                     "Install math, controller and analysis dependencies")
class ShardedMathTests(unittest.TestCase):
    def test_shard_merge_preserves_native_records_and_rejects_incompatible_inputs(self):
        root = Path(voc_baseline.__file__).resolve().parents[1]
        models = [root / "artifacts/gain-study-20261109/run/models" / f"{n}-0.1.json"
                  for n in ("gain-cost", "confidence")]
        model_metadata = json.loads(models[0].read_text())["collection_manifest"]["model"]

        class Stub(FixtureBackend):
            fixture_only = False

            def __init__(self, *args):
                self.metadata = {**model_metadata, "versions": {"torch": "synthetic"}, "gpu_name": None}

            def generate(self, prefix, max_tokens, seed, *, reasoning, sampling=None):
                text = "2 + 2 = 4" if reasoning else ("STOP" if sampling else r"\boxed{4}")
                return Generation(self.encode(text), text, "length" if reasoning else "eos", 0.)

        ids = ["test-shard-1", "test-shard-2"]
        data_path = root / "configs/math500_full_answer_eval.json"
        cfg = load_config(data_path)
        cfg.data.limit = 1
        selection = {"source": "synthetic", "resolved_revision": cfg.data.revision,
                     "selection_seed": 42, "fingerprint": "synthetic"}
        problems = [Problem(ids[0], "Double 2.", "4", "math"), Problem(ids[1], "Double 3.", "6", "math")]
        with patch("scripts.run_math500_shard.load_problems", return_value=(problems, {**selection, "ids": ids})):
            chosen, metadata = select(cfg.data, ids, 1, 2)
            self.assertEqual(([p.id for p in chosen], metadata["ids"]), (ids[1:], ids[1:]))
            with self.assertRaisesRegex(ValueError, "sealed cohort"):
                select(cfg.data, list(reversed(ids)), 1, 2)

        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            directory = Path(tmp)
            data = cfg.to_dict()
            pipeline.write_json(directory / "data.json", data)
            specs = json.loads((root / "configs/math500_compare.json").read_text())
            specs["run_config"] = "data.json"
            spec = directory / "settings.json"
            pipeline.write_json(spec, specs)
            stack.enter_context(patch.object(runner, "HFBackend", Stub))
            stack.enter_context(patch.object(pipeline, "HFBackend", Stub))
            bases, policies = [], []
            for i, problem in enumerate(problems):
                with contextlib.ExitStack() as cohort:
                    for module in (runner, pipeline):
                        cohort.enter_context(patch.object(module, "load_problems",
                            return_value=([problem], {**selection, "ids": [problem.id]})))
                    bases.append(directory / f"base{i}")
                    policies.append(directory / f"policy{i}")
                    with contextlib.redirect_stdout(io.StringIO()):
                        runner.run(cfg, bases[-1])
                        compare(spec, models, policies[-1], meta=True)
                    if i:
                        for method, dest in (("baseline", bases[-1]), ("comparison", policies[-1])):
                            pipeline.write_json(dest / "selection.json", dict(method=method, start=i, stop=i+1,
                                ordered_ids_sha256=IDS_SHA256, ids=[ids[i]], dataset_revision=cfg.data.revision,
                                selection_seed=42))

            with self.assertRaisesRegex(ValueError, "Missing"):
                merge(ids, bases, policies[:1], directory / "missing")
            with self.assertRaisesRegex(ValueError, "overlapping"):
                merge(ids, [bases[0], bases[0]], [policies[0], policies[0]], directory / "overlap")
            policy_file = policies[1] / "manifest.json"
            original = policy_file.read_bytes()
            changed = json.loads(original)
            changed["source_sha256"] = "different"
            pipeline.write_json(policy_file, changed)
            summary_path = policies[1] / "summary.json"
            original_summary = summary_path.read_bytes()
            changed_summary = json.loads(original_summary)
            changed_summary["inputs_sha256"]["manifest.json"] = hashlib.sha256(policy_file.read_bytes()).hexdigest()
            pipeline.write_json(summary_path, changed_summary)
            with self.assertRaisesRegex(ValueError, "Incompatible comparison shard"):
                merge(ids, bases, policies, directory / "incompatible")
            self.assertFalse((directory / "incompatible").exists())
            policy_file.write_bytes(original)
            summary_path.write_bytes(original_summary)
            result = directory / "combined"
            merge(ids, bases, policies, result)
            points = report(result / "baseline", result / "comparison", directory / "report")
            self.assertTrue(all(p["questions"] == 2 and p["accuracy"] == .5 for p in points))
            for method, dirs, filename in (("baseline", bases, "records.jsonl"), ("comparison", policies, "rollouts.jsonl")):
                self.assertEqual((result / method / filename).read_bytes(), b"".join((d / filename).read_bytes() for d in dirs))
                manifest = json.loads((result / method / "manifest.json").read_text())
                self.assertEqual(manifest["dataset"]["ids"], ids)
                self.assertEqual(manifest["aggregation"]["shard_count"], 2)
