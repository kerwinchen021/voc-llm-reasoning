# VoC research publishing workflow

Established 2026-11-14 at the user's request. Branch: `panfeng-jiang`.

## Destinations

- Notion project: https://app.notion.com/p/418dffaee8d881169c97e138ff6f741e
- Experiment plan: https://app.notion.com/p/418dffaee8d88173bb30d739f1edaa5f
- Professor Idea page: https://app.notion.com/p/418dffaee8d8817ca45efb0cfa7f88d7
- Experiment-log parent: https://app.notion.com/p/418dffaee8d8813dbe98cbdda085ff24
- First archived result: https://app.notion.com/p/418dffaee8d88187b016c93854b4fe94
- Maintenance page: https://app.notion.com/p/418dffaee8d881f3a38cff0ccf2465a5
- Manuscript and downloadable source package: https://app.notion.com/p/418dffaee8d881c594d6dcf29f6e708e
- Local paper: `paper/icml2027/main.tex`, official ICML 2027 style.
- Overleaf: user signed in; project upload awaits browser connection. Never report a project as created without a verified URL and compiled result.
- Training: user's existing Vast.ai instance labelled `panfeng`. Activate only after verifying configuration, current workload and a finite spending/time limit; Inactivate after saving and verifying results. Preserve instance and disk. Do not Destroy.

## Every completed experiment

1. Save raw results, split hashes, code/model revisions, seeds, action traces, complete generated tokens, timing definitions and compute ledger.
2. Regrade and audit results; keep failed and incomplete stages labelled.
3. Commit a genuine stage to `panfeng-jiang` and push. Do not fabricate or backdate activity.
4. Add a new dated child page under the Notion experiment log. Include: research question, protocol, data split, exact model, training location, three main experiment tables, uncertainty, measured figures, architecture, failures, and next action.
5. Link the immutable commit and source files. Upload figures to Notion itself; private GitHub images are not public embed URLs.
6. Update the project status and checklist. Preserve historical result pages.

## Maintaining the professor-facing Idea page

- Keep intuition, derivation, framework diagram and the latest verified results together.
- Distinguish the primary validated policy, highest absolute accuracy point, and strongest baseline. There need not be one universal best checkpoint.
- Promote a new best policy only after the registered validation/confirmation comparison supports it. Preliminary wins remain preliminary.
- Preserve comparator, dataset, cohort size, seed count, complete token definition and confidence intervals. Never pool incompatible studies to improve the headline.

## Updating the full paper

For each meaningful, verified improvement, revise the complete manuscript: title/abstract claims, motivation, related work, method, protocol, all three experiment results, figures, ablations, limitations, conclusion and reproducibility appendix. Do not merely append a new number while leaving old claims inconsistent.

Compile the PDF, render all pages and inspect layout. Keep the official style unmodified. Use anonymous review mode; a private author block may retain the proposal's ordering pending author review. Write an accurate AI-use statement and recheck the target year's official requirements before submission.

No submission, email to professors, or public release is implied by this workflow. The user has requested preparation and maintenance in their private Notion, Overleaf and GitHub branch.

## Connection status and continuation

The original chat remains blocked by `Local browser use is disabled in Work settings`. On 2026-11-14, the continuation chat successfully connected to both existing built-in-browser tabs and read authenticated pages. Vast.ai showed `panfeng` as Inactive; Overleaf showed the project list. No login reset, permission change, instance activation or paper upload was needed for that check. Browser availability is chat-specific in these observations; do not infer that the original chat recovered.

At the user's request, pending work now continues in chat `01a1dbb8-395f-7c81-a4f9-3171dab5d0b6`, using the same repository and branch. The complete transfer record, latest CPU diagnostic and execution boundaries are in [CONTINUATION_20261114.md](CONTINUATION_20261114.md). Do not bypass access restrictions via cookies, CDP, browser profile files or alternate UI automation.
