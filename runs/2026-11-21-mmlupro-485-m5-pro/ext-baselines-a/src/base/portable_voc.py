"""Verify and run the handoff with unmodified historical registration files."""

import argparse
from hashlib import file_digest
import importlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ORIGINAL_ROOT = '/Users/gavin0576/Documents/ChatGPT/LLM Generative AI/'
PROJECT = Path('research/stochastic_voc')
MODEL = Path('work/p12-qwen-fp16/model.safetensors')
REPO = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
MODEL_SHA = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
MODEL_BYTES = 1503300328
MATH = PROJECT / 'mmlupro-numeric-math-v1' / 'REGISTRATION.json'
CROSS = PROJECT / 'mmlupro-numeric-cross-subject-v1' / 'REGISTRATION.json'
TAIL = MATH.with_name('TERMINAL_CONTEXT_ADDENDUM.json')
CUE = PROJECT / 'mathqa-finalization-cue-v1-development' / 'FROZEN_CUE_GATE.json'
Q_SHA = '5497fb1bdf98d9e0ddae4dce72768b56462b6892344aab084ec60e2d6e672baa'


def hash_file(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def source_path(key):
    value = str(key)
    # Two newer registrations were sealed with paths under the first replay
    # extraction. Substitute those specific historical prefixes and still
    # verify each bound file against its original registration hash.
    for historical_root in (ORIGINAL_ROOT, "/private/tmp/voc485.Fo4XB3/", "/tmp/voc485.Fo4XB3/"):
        if value.startswith(historical_root):
            value = value[len(historical_root):]
            break
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Source is outside the extracted workspace: {key}')
    return path


def verify_inputs(path, expected):
    location = source_path(path)
    if hash_file(location) != expected:
        raise ValueError(f'Registration hash mismatch: {path}')
    plan = json.loads(location.read_text(encoding='utf-8'))
    for key, checksum in plan['sha256'].items():
        if hash_file(source_path(key)) != checksum:
            raise ValueError(f'Registered source hash mismatch: {key}')
    return plan


def check():
    seen = set()
    for path in (MATH, CROSS, CUE, TAIL):
        plan = verify_inputs(path, hash_file(source_path(path)))
        seen.update(source_path(k) for k in plan['sha256'])
        print(f'OK {path}')
    q = ROOT / PROJECT / 'budget-online-v1/checkpoints/original70.json'
    assert hash_file(q) == Q_SHA
    if (ROOT / MODEL).exists():
        assert hash_file(ROOT / MODEL) == MODEL_SHA
        print('Pinned reasoner weights verified.')
    print(f'Verified {len(seen)} unique registered dependency paths and Original70.')


def fetch_model():
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    local = ROOT / MODEL
    if local.exists():
        if hash_file(local) != MODEL_SHA:
            raise ValueError('The existing model file differs from the pinned weight file.')
        print(f'Verified {MODEL}')
        return
    url = hf_hub_url(REPO, MODEL.name, revision=REVISION)
    receipt = get_hf_file_metadata(url, token=False, timeout=30)
    if (receipt.commit_hash, receipt.etag, receipt.size) != (REVISION, MODEL_SHA, MODEL_BYTES):
        raise ValueError('The public model file metadata differs from the recorded weight identity.')
    result = Path(hf_hub_download(REPO, MODEL.name, revision=REVISION, token=False, local_dir=local.parent))
    if result.resolve() != local.resolve() or hash_file(local) != MODEL_SHA:
        raise ValueError('Downloaded weight hash mismatch.')
    print(f'Verified {MODEL}')


def bridge():
    module = importlib.import_module('stochastic_voc.verify_gate_bridge')
    module.verify_inputs = verify_inputs


def audit_math():
    bridge()
    from stochastic_voc import mmlupro_numeric_control_online as study
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    plan = verify_inputs(MATH, hash_file(ROOT / MATH))
    proof = study.read(study.OUTPUT / 'AUDIT.json')
    cfg, _ = settings(study.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(cfg.data)[0]}
    totals = {arm: [0, 0, 0] for arm in study.ARMS}
    for file, ids, seed in study.batches(plan):
        if hash_file(source_path(file)) != proof['batch_hashes'][str(file)]:
            raise ValueError(f'Archived batch hash mismatch: {file}')
        block = study.read(file)
        assert block['ids'] == ids and block['seed'] == seed
        for arm, total in totals.items():
            for q, row in zip(ids, block['arms'][arm]['rows'], strict=True):
                assert q == row['problem_id'] and seed == row['seed']
                hit, tokens = study.parent.regrade(row, bank[q])
                total[0] += 1
                total[1] += hit
                total[2] += tokens
    for i, (arm, (n, correct, tokens)) in enumerate(totals.items()):
        assert n == 1200 and abs(correct / n - proof['accuracy'][i]) < 1e-12
        assert abs(tokens / n - proof['tokens'][i]) < 1e-12
        print(f'{arm}: {n} confirmed, {100 * correct/n:.2f}% correct, {tokens/n:.2f} generated tokens per question')


def run_terminal():
    bridge()
    from stochastic_voc import mmlupro_terminal_context_probe as study
    study.run()


def run_cross():
    bridge()
    from stochastic_voc import mmlupro_cross_subject_online as study
    study.run()


def main():
    os.chdir(ROOT)
    commands = {'verify': check, 'fetch-model': fetch_model, 'audit-math': audit_math,
                'run-terminal': run_terminal, 'run-cross': run_cross}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=commands)
    commands[parser.parse_args().action]()


if __name__ == '__main__':
    main()
