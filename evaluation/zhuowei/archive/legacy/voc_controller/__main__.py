from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .budget import plan
from .evaluate import evaluate, offline_report
from .model import load_controller, fit
from .pipeline import collect, diagnostics, new_output, targets, write_json
from .tradeoff import analyze
from .compare import compare, summarize
from .extend import extend
from .seal import seal_choices


def main(argv=None):
    parser = argparse.ArgumentParser(description='VoC rollouts, CPU controller fitting, and one-decision evaluation')
    commands = parser.add_subparsers(dest='command', required=True)
    planning = commands.add_parser('plan')
    planning.add_argument('--config', required=True)
    planning.add_argument('--tokens-per-second', type=float)
    sampling = commands.add_parser('collect')
    sampling.add_argument('--config', required=True)
    sampling.add_argument('--output', required=True)
    batched = commands.add_parser('collect-batched', help='Batched vLLM training labels; not deployment timing')
    batched.add_argument('--config', required=True)
    batched.add_argument('--output', required=True)
    training = commands.add_parser('train')
    training.add_argument('--input', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--penalty', type=float, default=0.1, help='Cost per 1024 generated tokens')
    training.add_argument('--seconds-weight', type=float, default=0.0, help='Tool/controller seconds expressed in token-cost units')
    training.add_argument('--epochs', type=int, default=300)
    training.add_argument('--ensemble', type=int, default=5)
    training.add_argument('--learning-rate', type=float, default=0.01)
    training.add_argument('--ranking-weight', type=float, default=0.2)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--no-budget', action='store_true')
    training.add_argument('--unpaired', action='store_true', help='Keep one randomly selected training action per state; removes within-state ranking pairs')
    training.add_argument('--exclude-action', action='append', choices=['CONTINUE', 'VERIFY', 'RESTART'], default=[])
    gain = commands.add_parser('train-gain-suite', help='Paired gain/cost heads and matched baselines; no test data')
    gain.add_argument('--inputs', nargs='+', required=True)
    gain.add_argument('--output', required=True)
    testing = commands.add_parser('evaluate')
    testing.add_argument('--config', required=True)
    testing.add_argument('--model', required=True)
    testing.add_argument('--output', required=True)
    testing.add_argument('--greedy', action='store_true', help='Disable conservative STOP fallback')
    tradeoff = commands.add_parser('tradeoff', help='Offline development cost/accuracy frontier and optional CPU fitting')
    tradeoff.add_argument('--input', required=True)
    tradeoff.add_argument('--output', required=True)
    tradeoff.add_argument('--penalties', nargs='+', type=float, default=[0., .05, .1, .2, .4, .8])
    tradeoff.add_argument('--bootstrap-samples', type=int, default=5000)
    tradeoff.add_argument('--seed', type=int, default=42)
    tradeoff.add_argument('--fit-controllers', action='store_true')
    tradeoff.add_argument('--epochs', type=int, default=300)
    tradeoff.add_argument('--ensemble', type=int, default=5)
    tradeoff.add_argument('--deployment-queries', nargs='+', type=int, default=[100, 1000, 10000])
    comparison = commands.add_parser('compare', help='Frozen policies on new questions, sharing paired action outcomes')
    comparison.add_argument('--config', required=True)
    comparison.add_argument('--models', nargs='+', required=True)
    comparison.add_argument('--output', required=True)
    comparison.add_argument('--self-assess', action='store_true', help='Counted, single-call metacognitive action baseline')
    rescore = commands.add_parser('summarize-comparison', help='Summarize recorded frozen choices without inference or fitting')
    rescore.add_argument('--input', required=True)
    extension = commands.add_parser('extend', help='Add training rollout repeats to immutable saved prefixes')
    extension.add_argument('--config', required=True)
    extension.add_argument('--parent', required=True)
    extension.add_argument('--output', required=True)
    sealing = commands.add_parser('seal-choices', help='Commit secondary choices without reading test outcomes')
    sealing.add_argument('--comparison', required=True)
    sealing.add_argument('--model', required=True)
    sealing.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan':
            if args.tokens_per_second is not None and not math.isfinite(args.tokens_per_second):
                raise ValueError('tokens-per-second must be finite')
            result = plan(args.config, args.tokens_per_second)
        elif args.command == 'collect':
            result = collect(args.config, args.output)
        elif args.command == 'collect-batched':
            from .collect_batch import collect_batched
            result = collect_batched(args.config, args.output)
        elif args.command == 'train':
            if args.epochs <= 0 or args.ensemble < 2:
                raise ValueError('epochs must be positive; ensemble must be >= 2')
            if any(not math.isfinite(v) or v < 0 for v in (args.penalty, args.seconds_weight, args.ranking_weight)):
                raise ValueError('Cost and ranking weights must be finite and nonnegative')
            if not math.isfinite(args.learning_rate) or not 0 < args.learning_rate <= 0.1:
                raise ValueError('learning-rate must be in (0, 0.1]')
            items, manifest = targets(args.input, args.penalty, args.seconds_weight)
            model, result = fit(items, epochs=args.epochs, ensemble=args.ensemble,
                                learning_rate=args.learning_rate, ranking_weight=args.ranking_weight,
                                seed=args.seed, fixture_only=manifest['fixture_only'],
                                penalty=args.penalty, seconds_weight=args.seconds_weight,
                                no_budget=args.no_budget, unpaired=args.unpaired, exclude_actions=args.exclude_action)
            model.artifact['collection_manifest'] = manifest
            model.artifact['input_sha256'] = {
                name: hashlib.sha256((Path(args.input)/name).read_bytes()).hexdigest()
                for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')}
            output = new_output(args.output)
            write_json(output / 'model.json', model.artifact)
            write_json(output / 'targets.json', items)
            result['label_diagnostics'] = diagnostics(items)
            result['offline_policy'] = offline_report(model, items)
            write_json(output / 'training_report.json', result)
        elif args.command == 'train-gain-suite':
            from .train_gain import train_suite
            registry = train_suite(args.inputs, args.output)
            result = {k: registry[k] for k in ('training_questions', 'calibration_questions', 'cpu_fit_wall_s', 'models')}
        elif args.command == 'tradeoff':
            report = analyze(args.input, args.output, penalties=args.penalties,
                             bootstrap_samples=args.bootstrap_samples, seed=args.seed,
                             fit_controllers=args.fit_controllers, epochs=args.epochs,
                             ensemble=args.ensemble, deployment_queries=args.deployment_queries)
            result = {k: report[k] for k in ('scope', 'questions', 'fixed_policies',
                                            'randomized_frontier_names', 'adjacent_frontier_switch_penalties')}
            result['learned_penalties_fitted'] = len(report['learned_calibration_diagnostics'])
            result['output'] = str(Path(args.output))
        elif args.command == 'compare':
            result = compare(args.config, args.models, args.output, meta=args.self_assess)
        elif args.command == 'summarize-comparison':
            result = summarize(args.input)
        elif args.command == 'extend':
            result = extend(args.config, args.parent, args.output)
        elif args.command == 'seal-choices':
            result = seal_choices(args.comparison, args.model, args.output)
        else:
            model = load_controller(json.loads(Path(args.model).read_text()))
            result = evaluate(args.config, model, args.output, conservative=not args.greedy)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
