# Merge queue

Hold queue requests until this configuration is on `main` and its behavior has
been verified in Mergify. Before activation, provision the `mergify-ready`
label and verify that GitHub protections route changes to `main` through the
queue. GitHub protection changes require separate owner authorization. Keep
Test Engine in collection-only mode with automatic retries and quarantine off.

[AWS ends support for Amazon Q on GitHub](https://docs.aws.amazon.com/en_en/amazonq/latest/qdeveloper-ug/amazon-q-for-github.html)
on January 30, 2027. Before activation, verify an owner-approved replacement
on a fresh PR head. Record its check name, app slug and completed review, then
update both queue stages and this guide together. Until that change lands,
a missing Amazon Q result blocks the queue. Do not waive it at retirement.

## Qualify a pull request

1. Record the pull request head and current `main` SHAs. Update the branch and
   wait for any stack predecessors or other dependencies.
2. Verify the [required checks](../.mergify.yml) on that head, including
   both Qodana results and both Aikido apps. Only a pending `qlty usage`
   quota warning is exempt. Both `qlty check` and `qlty fmt` must pass
   from `qltysh`. Hold if either status is missing.
3. Link each review to the head SHA and record how findings were resolved.
   Inspect the reports from Blocks, Kilo, CodeRabbit, cubic, Vortex and
   Amazon Q, plus evidence for CodeAnt, Greptile and Codex security review.
   A green check can accompany an inline finding or a skipped review. A
   neutral Vortex result can mean automatic review was off. In that case,
   obtain a manual Vortex review on the same head before proceeding.
   Pending, missing, skipped or quota-blocked required reviews hold the
   queue. Confirm there are no outstanding requests for review or changes
   and no unresolved threads.
4. As `rmems`, post an `agoge-forger/reviewed-head` success status on the
   reviewed commit, with a link to the evidence. Verify the author and both
   SHAs, apply `mergify-ready`, and send `@mergifyio queue`. Mergify matches the
   status by context and restricts queue and requeue commands to `rmems`.
   Keep the queue on hold if the status author cannot be verified.

A push, a base change, a reopened finding, or a required review rerun
invalidates qualification. Before starting a same-commit rerun, or as soon as
an external change is known, set `agoge-forger/reviewed-head` to pending on
the previously qualified SHA, dequeue the pull request, and remove
`mergify-ready`. Restore qualification after collecting fresh evidence.
Hold the queue if a review can change during queueing without a reliable
signal or prior maintainer invalidation.

Mergify is configured to check the pull request head in place. If a temporary
batch commit appears, hold the queue and verify which SHA Mergify is reading.

## Conditional jobs

Only `python-quality`, `config-contracts` and `consumer-contract` may be absent
when their [workflow path filters](../.github/workflows) exclude the entire
diff. For example, a README change requires `config-contracts`. Check both
paths of a rename and verify the full diff if GitHub truncates it. Keep the
queue filters in sync with workflow edits. A job that reports must pass.
The Python smoke test requires manual dispatch and Claude requires a mention.
Neither is a routine pull request check. Record any intentional optional skip.

## CodeFactor

Verify dashboard analysis for `main` and pull requests before activation.
Keep security, complexity, and duplication analysis enabled. The rollout
retains existing analyzer settings. Local build outputs (`build/`, `dist/`,
`.venv/`) are already ignored by Git. Use CodeFactor's
[documented file settings](https://docs.codefactor.io/common-tasks/ignoring-files/)
if an exclusion is needed for generated, vendor, or build paths.
