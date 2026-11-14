# Vast.ai panfeng instance: execution contract

User instruction, 2026-11-14: use the existing instance labelled `panfeng`, Activate for the experiment, Inactivate when finished, and preserve the instance and disk. Do not Destroy. The user prefers browser management and asked us to retrieve the connection details there. Latest preference: use the built-in browser, where the user will sign in, rather than their personal Chrome session.

Current status: user reports the instance is inactive. Browser tools returned `Local browser use is disabled in Work settings`, after both the @Chrome mention and a direct built-in-browser creation request. App-panel requests to show Vast.ai and Overleaf returned `queued`; page visibility and login have not been verified. No instance has been activated, no credentials retrieved, and no new training launched in this task.

## On connection

1. Open the official Instances page and identify the exact label and instance ID; record GPU model, GPU count, memory, image, disk, expiry, per-hour compute and storage/network prices. Do not start another rental if it cannot be scheduled.
2. Inspect logs and existing workload. Prepare an isolated working directory; do not overwrite other tasks.
3. Establish a finite runtime and incremental spending cap before a paid unattended run. The previous GCP ledger is separate from Vast.ai credit. The latest user instruction does not specify a new Vast.ai dollar limit; inspect the actual price and settle a concrete limited pilot before launching the overnight matrix.
4. Activate the existing instance, use its existing SSH access, and run `scripts/vast_preflight.sh` inside it. Never copy private keys or account API tokens into the repository or chat. If access cannot be established, return the instance to inactive rather than leave it billing.
5. Deploy a pinned source archive with only necessary data and model weights. Keep both VoC and controls in the same environment, eager mode, CUDA Graph disabled. Validate the short smoke test before the bounded pilot.
6. Execute the 96-training-question repeated-pair pilot described in the experiment plan, only once its implementation and budget are reviewed. This runbook itself does not implement or launch that new experiment.
7. Set a process deadline plus a provider-level Stop safeguard using supported instance-scoped access if available. A process exit alone does not stop the rental. Confirm the provider Stop path before unattended work.
8. Copy results and checksums off the instance, audit, commit and push to `panfeng-jiang`, update the Notion result page, and Inactivate the instance. Verify provider state is inactive/stopped. Preserve disk and instance.

Vast.ai documents that stopped instances preserve data but continue storage billing. Re-activation also depends on GPU availability. This retention cost is consistent with the user's explicit instruction to keep the instance.

Sources: [official instance management](https://github.com/vast-ai/docs/blob/main/guides/instances/manage-instances.mdx), [official pricing](https://github.com/vast-ai/docs/blob/main/guides/instances/pricing.mdx), [instance-scoped Stop guidance](https://github.com/vast-ai/docs/blob/main/guides/reference/faq/instances.mdx).
