"""Figure for v66 (per-token decisions) + v65 partial (checks every 32 tokens): nested accuracy at matched token budgets."""
import json, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
v66, v65, out = sys.argv[1], sys.argv[2], sys.argv[3]
A = json.load(open(v66))['nested']; B = json.load(open(v65))['nested']
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))

def curve(ax, N, key, label, color, ls='-', mk='o'):
    if key not in N or not N[key]: return
    pts = sorted((v['tok'], v['acc']) for v in N[key].values())
    xs, ys = [], []
    for x, y in pts:
        if not ys or y > ys[-1] + 1e-9 or x > xs[-1] + 1: xs.append(x); ys.append(y)
    ax.plot(xs, ys, ls=ls, marker=mk, color=color, label=label, lw=2, ms=5)

# panel 1: per-token decisions vs rules (v66)
a = ax[0]
for key, lab, c, ls in [('fixed', 'fixed stop position', '#9aa5ab', '--'), ('probe', 'probe threshold (Zhang et al./LYNX-style)', '#7d8a91', ':'),
                        ('dynasor', 'answer unchanged r tokens (Dynasor-style)', '#b0b0b0', '-.'), ('deer', 'answer confidence (DEER-style)', '#c9c9c9', '--'),
                        ('Q-free-greedy-D1', 'per-token Q, greedy (argmax)', '#d0632a', '-'), ('Q-free-softmax-D1', 'per-token Q, sampled (softmax)', '#1f6f8b', '-'),
                        ('Q-free-greedy-D16', 'Q every 16 tokens, greedy', '#2e7d4f', '-')]:
    curve(a, A, key, lab, c, ls)
a.set_title('Qwen3-0.6B: decide at every token', loc='left'); a.set_xlabel('generated tokens per question'); a.set_ylabel('accuracy (%)')
a.legend(fontsize=7.8, frameon=False, loc='upper left')

# panel 2: greedy vs sampled, decide every token vs every 16 tokens (free state), nested accuracy at three budgets
a = ax[1]; import numpy as np
bs = ['250', '300', '400']; combos = [('Q-free-greedy-D1', 'every token, greedy', '#e8a27c'), ('Q-free-softmax-D1', 'every token, sampled', '#1f6f8b'),
                                     ('Q-free-greedy-D16', 'every 16, greedy', '#2e7d4f'), ('Q-free-softmax-D16', 'every 16, sampled', '#8fc1a4')]
w = 0.2
for i_, (k, lab, c) in enumerate(combos):
    ys = [A[k][b]['acc'] if b in A.get(k, {}) else np.nan for b in bs]
    a.bar(np.arange(len(bs)) + (i_ - 1.5) * w, ys, w, color=c, label=lab)
rb = [max(A[k][b]['acc'] for k in ('fixed', 'probe', 'dynasor', 'deer') if b in A[k]) for b in bs]
for x, y in enumerate(rb): a.plot([x - 0.45, x + 0.45], [y, y], color='#5d6c73', ls='--', lw=1.5, label='best rule' if x == 0 else None)
a.set_xticks(range(len(bs))); a.set_xticklabels([f'<= {b} tokens' for b in bs]); a.set_ylabel('accuracy (%)'); a.set_ylim(15, 45)
a.set_title('Greedy vs sampled per-step policy', loc='left'); a.legend(fontsize=8, frameon=False, ncol=2, loc='upper left')

# panel 3: v65 partial, checks every 32 tokens vs write-ups on the same trace (VoC-S)
a = ax[2]
for key, lab, c, ls in [('fixed', 'best fixed (single / vote)', '#9aa5ab', '--'), ('deepconf', 'confidence-weighted vote (DeepConf-style)', '#b0b0b0', ':'),
                        ('voca', 'anytime VoC (short answer every 32 tok)', '#1f6f8b', '-'), ('vocs', 'VoC-S, same trace continued', '#d0632a', '-')]:
    curve(a, B, key, lab, c, ls)
a.set_title('Qwen3-0.6B: 1,100 dev questions, 3 traces', loc='left'); a.set_xlabel('generated tokens per question'); a.set_ylabel('accuracy (%)')
a.legend(fontsize=8, frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(out, dpi=150); print('ok', out)
