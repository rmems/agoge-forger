# Merge queue

**The proposed queue is locked.** Every GitHub PR has a positive number.
The shared `number<1` condition therefore blocks queue, requeue and merge
even with the owner command, the opt-in label and all green checks. Until
the configuration lands, the default branch's policy still applies. Do not
queue this rollout or publish manual success statuses to test it.

## Requirements for activation

The [Claude workflow](../.github/workflows/claude.yml) has `statuses: write`.
The bare `agoge-forger/reviewed-head` and `agoge-forger/qodana-report-reviewed`
contexts cannot prove who issued them. Checking the command sender only
authenticates the request. Keep the lock until a reviewed configuration
change meets all of these requirements.

- Verify an owner-controlled GitHub App on a fresh PR. Require both
  attestations by the actual app slug and check name wherever applicable.
  Require evidence of owner approval bound to repository, PR number, head
  SHA, base branch and base SHA. A second PR sharing a commit must not be
  able to reuse the first PR's evidence.
- Prove the binding at admission and immediately before merge. A matching
  status from another publisher, an old base, a changed target or a stale
  approval must hold. App qualification alone cannot distinguish two PRs
  on the same commit. If the integration cannot enforce that distinction
  or invalidate evidence promptly, keep the lock.
- Verify the opt-in label, branch protections, current CI, reviewer coverage
  and queue behavior before enabling requests. Protection changes require
  separate authorization. Keep Test Engine collection-only with automatic
  retries and quarantine off.

[AWS ends support for Amazon Q on GitHub](https://docs.aws.amazon.com/en_en/amazonq/latest/qdeveloper-ug/amazon-q-for-github.html)
on January 30, 2027. Before activation, verify an owner-approved replacement
on a fresh PR head. Record its check name, app slug and completed review, then
update both queue stages and this guide together. Until that change lands,
a missing Amazon Q result blocks the queue. Do not waive it at retirement.

## Qualification after activation

1. Record the pull request head and current `main` SHAs. Update the branch and
   wait for any stack predecessors or other dependencies.
2. Verify the [required checks](../.mergify.yml) on that head, including
   [Qodana](#read-only-qodana-runs) and both Aikido apps. Only a pending `qlty usage`
   quota warning is exempt. Both `qlty check` and `qlty fmt` must pass
   from `qltysh`. Hold if either status is missing.
3. Link each review to the head SHA and record how findings were resolved.
   Inspect the reports from Blocks, Kilo, CodeRabbit, cubic, Vortex and
   Amazon Q, plus evidence for CodeAnt, Greptile and Codex security review.
   A green check can accompany an inline finding or a skipped review. A
   neutral Vortex result can mean automatic review was off. In that case,
   obtain a manual Vortex review on the same head before proceeding.
   Pending, missing, skipped or quota-blocked required reviews hold the
   queue. Check GitHub's full list of requested users and teams, including
   read-only reviewers. Mergify's `review-requested` only sees reviewers with
   write, maintain or admin access. Confirm there are no outstanding requests
   for review or changes and no unresolved threads.
4. Verify the trusted publisher's evidence for this PR and both SHAs.
   Only `rmems` may then request queue or requeue with `mergify-ready`
   applied. The label alone must never enqueue a PR.

A push, a base change, a new review request, a reopened finding or a required
review rerun invalidates qualification. Before requesting another review,
retargeting or starting a rerun, revoke both applicable attestations, dequeue
the pull request and remove `mergify-ready`. Do the same immediately for
external changes. Restore qualification after collecting fresh evidence.
Hold the queue if a review can change during queueing without a reliable
signal or prior maintainer invalidation.

Mergify is configured to check the pull request head in place. If a temporary
batch commit appears, hold the queue and verify which SHA Mergify is reading.

## Conditional jobs

The jobs `python-quality`, `config-contracts` and `consumer-contract` may be absent
when their [workflow path filters](../.github/workflows) exclude the entire
diff. For example, a README change requires `config-contracts`. Check both
paths of a rename and verify the full diff if GitHub truncates it. Keep the
queue filters in sync with workflow edits. A job that reports must pass.
Retargeting a stack sends a `pull_request` `edited` event. The three filtered
workflows evaluate the new diff and Qodana recomputes its comparison. Other
PR edits can also rerun checks. Verify runs against the new base even if
the head SHA stayed the same. For example, retargeting a docs-only change
to include `configs/` requires a fresh `config-contracts` pass. If a run
is missing, hold the PR until the branch is updated and CI completes.

The Python smoke test requires manual dispatch and Claude requires a mention.
Neither is a routine pull request check. Record any intentional optional skip.

## Read-only Qodana runs

Always require the `qodana` job to pass at the zero-finding threshold. Require
`Qodana for Python` to pass whenever it reports. On a fork or Dependabot PR
only, the [action can fall back to annotations](https://github.com/JetBrains/qodana-action/blob/3e8d76ff0e0241618abd808682f426afe84bab3f/scan/src/annotations.ts#L73-L78)
if the token lacks write access. Never grant it extra permissions.

If the report check is absent, verify the permission error in the run log,
match the run and `qodana-report` artifact to the current head, and inspect
the report for new findings. The trusted publisher must verify the owner's
review of that artifact for this PR, head and base. Missing evidence or any
unsuccessful report check holds the queue even with an attestation.

## CodeFactor

Verify dashboard analysis for `main` and pull requests before activation.
Keep security, complexity, and duplication analysis enabled. The rollout
retains existing analyzer settings. Local build outputs (`build/`, `dist/`,
`.venv/`) are already ignored by Git. Use CodeFactor's
[documented file settings](https://docs.codefactor.io/common-tasks/ignoring-files/)
if an exclusion is needed for generated, vendor, or build paths.
