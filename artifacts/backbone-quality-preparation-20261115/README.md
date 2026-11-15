# Second-backbone quality development preparation

64 training questions × 4 repeats × 3 actions; pinned DeepSeek-R1-Distill-Llama-8B, complete final-answer allowance 4096. Separate prefix, hidden-state and outcome processes keep one model copy on GPU. Each outcome batch has a prior seal and durable checkpoint.

No GPU run has been performed for this protocol. The preparation QA rechecks 24 archived hardware-preflight actions and confirms rejection of corrupted token counts and RNG seeds; this is not a new performance result. Answers remain local and are opened for grading only after trace audit.

A stronger backbone must be compared with its own fixed, constant and learned controls. Its absolute accuracy cannot establish a controller advantage over a smaller backbone. Fresh validation and confirmation remain separate.

`FIT_PROTOCOL.json` freezes seven candidate heads, eight token prices, four outer folds and three inner folds before new GPU outcomes. The development gate requires at least 0.5 percentage point higher accuracy and 5% fewer full tokens than both the nested best-fixed and same-information quality-only controls. `scripts/fit_backbone_quality.py` consumes audited arrays, rejects changed sources or late protocol registration, and holds out entire questions with all repeats. No new development result is claimed.

After a complete acquisition, run the trace auditor and then the fitter:

```bash
python -m scripts.audit_backbone_development --protocol artifacts/backbone-quality-preparation-20261115/PROTOCOL.json --source RUN_DIR --answer-bank TRAIN_BANK --output AUDIT_DIR
python -m scripts.fit_backbone_quality --protocol artifacts/backbone-quality-preparation-20261115/FIT_PROTOCOL.json --source RUN_DIR --audit-dir AUDIT_DIR --output NEW_RESULT_DIR
```

`FIT_PREPARATION_QA.json` records code verification on the existing eight-question hardware preflight. Its checks are not scientific evidence for the new 64-question protocol.
