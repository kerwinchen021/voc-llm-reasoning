"""Train compact finalization on the frozen model's actual reasoning prefixes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile

from stochastic_voc import verify_distill as recipe
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_draft_bridge import IDENTITY, ORIGINAL, verify_inputs
from voc_baseline.grading import numeric_value
from voc_baseline.inference import PROMPT, derived_seed
from voc_controller.pipeline import read_jsonl


JOB = 'verify-finalize-train-v12'
ROOT = Path('research/stochastic_voc') / JOB
CAPS = (64, 128)
V3 = Path('outputs/stochastic-development-v3-cloud/retrieved/outputs/stochastic-development-v3/collection320-r4')
SOURCES = {
    'verify-early-online-v5': 'original_state',
    'verify-shorter-online-v6': 'original_state',
    'verify-numeric-online-v8': 'reference_state',
    'verify-distill-online-v9': 'original_state',
    'verify-native-online-v10': 'original_state',
    'verify-program-online-v11': 'original_state',
}


def archived_states():
    identity = json.loads(ORIGINAL.read_text())['collection_manifest']['model']
    audit = json.loads((V3 / 'AUDIT.json').read_text())
    state_file = V3 / 'states.jsonl'
    assert digest(state_file) == audit['source_hashes'][state_file.name]
    manifest = json.loads((V3 / 'manifest.json').read_text())
    assert set(IDENTITY) <= set(identity) and all(manifest['model'][k] == identity[k] for k in IDENTITY)
    for entry in read_jsonl(state_file):
        if entry['partition'] == 'train':
            assert not entry['fixture_only']
            yield state_file, entry['state']
    for label, field in SOURCES.items():
        top = Path(f'outputs/stochastic-{label}-shared-61324302')
        folder = top / 'retrieved' / 'outputs' / f'stochastic-{label}'
        data = folder / 'episodes.jsonl'
        receipt = json.loads((top / 'COMPLETION.json').read_text())
        archive = top / 'results-final.tar.gz'
        assert receipt['results_retrieved'] and receipt['exit']['exit_code'] == 0
        assert digest(archive) == receipt['final_archive_sha256']
        with tarfile.open(archive) as package:
            member = package.extractfile(f'outputs/stochastic-{label}/episodes.jsonl')
            assert member is not None and hashlib.file_digest(member, 'sha256').hexdigest() == digest(data)
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert manifest['status'] == 'complete' and not manifest['fixture_only']
        assert all(manifest['model'][k] == identity[k] for k in IDENTITY)
        for entry in read_jsonl(data):
            yield data, entry[field]


def prepare():
    import pyarrow.parquet as pq

    if ROOT.exists():
        raise FileExistsError(ROOT)
    source = recipe.ROOT / 'REGISTRATION.json'
    config = verify_inputs(source, digest(source))
    assert digest(recipe.DATA) == recipe.SOURCE_SHA
    full = pq.read_table(recipe.DATA, columns=['question', 'answer']).to_pylist()
    training = []
    ids = {'archived': set(), 'teacher': set()}
    sources = {}
    for data, row in archived_states():
        pid = row['problem_id']
        assert pid.startswith('gsm8k:train:') and row['finish_reason'] != 'eos'
        teacher = full[int(pid.rsplit(':', 1)[1])]
        assert teacher['question'] == row['question']
        rationale, answer = teacher['answer'].rsplit('####', 1)
        short = re.sub(r'<<[^<>]+>>', '', rationale).strip()
        target = short+'\n'+r'\boxed{'+str(numeric_value(answer))+'}'
        cap = CAPS[derived_seed(row['prefix_seed'], pid, JOB) % len(CAPS)]
        training.append(dict(problem_id=pid, mode='archived', prompt_ids=row['prompt'],
                             reasoning_ids=row['reasoning'][:cap], target=target))
        ids['archived'].add(pid)
        if str(data) not in sources:
            sources[str(data)] = digest(data)
    for row in read_jsonl(config['source_rows']):
        if row['mode'] != 'solve':
            continue
        pid = row['problem_id']
        if pid in ids['archived']:
            continue
        training.append(dict(problem_id=pid, mode='teacher', question=row['question'],
                             target=row['target']))
        ids['teacher'].add(pid)
    counts = Counter(row['mode'] for row in training)
    assert counts['archived'] >= 850 and counts['teacher'] >= 2000
    ROOT.mkdir()
    examples, run = ROOT / 'examples.jsonl', ROOT / 'run.json'
    with examples.open('x') as handle:
        for row in training:
            append(handle, row)
    write(run, json.loads(source.with_name('run.json').read_text()))
    files = [examples, run, ORIGINAL, *(Path('stochastic_voc') / f'{mod}.py' for mod in
             (*recipe.V7_SOURCES, 'verify_distill', 'verify_finalize_distill'))]
    reg = ROOT / 'REGISTRATION.json'
    write(reg, dict(job=JOB, created_utc=utc(), source_rows=str(examples), rows=len(training),
          questions=sum(len(pid_set) for pid_set in ids.values()), counts=dict(counts),
          question_counts={mode: len(ids[mode]) for mode in ids}, caps=list(CAPS),
          archived_prefix_sources=sources, teacher_registration_sha256=digest(source),
          target='Complete compact rationale plus a boxed number after the frozen thinking boundary.',
          training_only=True, confirmation_generated=False, hyperparameters=recipe.token_scope(),
          sha256={str(path): digest(path) for path in files}))
    print(json.dumps(dict(sha256=digest(reg), counts=dict(counts), questions=sum(map(len, ids.values())))))


def anchored_pack(tokenizer, rows):
    dropped, examples = Counter(), []
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    opening, marker = encode('<think>\n'), encode('</think>')
    assert len(marker) == 1
    end = marker[0]
    done, close = encode('\n\n'), encode('\n</think>\n\n')
    for row in rows:
        target = encode(row['target']) + [tokenizer.eos_token_id]
        if row['mode'] == 'archived':
            context, thought = row['prompt_ids'], row['reasoning_ids']
        else:
            prompt = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': PROMPT.format(question=row['question'])}], tokenize=True,
                add_generation_prompt=True, enable_thinking=True)
            context = list(prompt)+opening
            rationale = row['target'].rsplit(r'\boxed{', 1)[0]
            tokens = encode(rationale)
            take = derived_seed(recipe.SEED, row['problem_id'], JOB) % 3
            thought = tokens[: (len(tokens)*take)//5]
        visible = context + thought + (done if thought and thought[-1] == end else close)
        if len(visible)+len(target) > recipe.MAX_SEQUENCE:
            dropped[row['mode']] += 1
            continue
        examples.append((visible+target, [-100]*len(visible)+target))
    return examples, dict(dropped)


def train(reg, sha, out, deadline):
    previous = recipe.pack
    recipe.pack = anchored_pack
    try:
        recipe.train(reg, sha, out, deadline)
    finally:
        recipe.pack = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        train(args.registration, args.sha256, args.output, args.deadline)
