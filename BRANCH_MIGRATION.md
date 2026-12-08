# Release branch migration audit

Audit snapshot: 2026-12-07. The verified release baseline is
`master` at `99f3b1ab0d535da802cc27e078e7bbaf024a0697`. Counts below
compare commit ancestry with that exact commit, not file equivalence. Branches
can move, so repeat the audit before making migration decisions.

| Branch | Audited tip | Commits absent from baseline | Disposition |
| --- | --- | --- | --- |
| `master` | `99f3b1ab0d535da802cc27e078e7bbaf024a0697` | 0 | Retain as verified baseline; do not advance during migration. |
| `main` | `d5a7e27bb91cd9653bb545a6e0027cb430694d68` | 1 | Retain; review `d5a7e27` (version bump) when reconciling. Baseline has 577 commits absent from this tip. |
| `metacount-package` | `d0fd9fbc6a3b0cff1138c2cb98c969bf9f4172b0` | 1 | Retain as an archive pending review of `d0fd9fb` (sparse risk models); do not assume it is included in master. |
| `detached` | `09e3d761acbc828e5237800a96e71a47d87a045e` | 0 | Retain as historical archive; ancestor of baseline. |
| `feature/joe-gumbel-copulas` | `51298f01992f595f26ff4aa26d5752bf9ec4a226` | 0 | Retain as historical archive; ancestor of baseline. |
| `claude/tender-cerf-xdw4r9` | `6647cb31aa1a0c4612e6d9b3c542ead2bb5273f8` | 10 | Retain as an archive pending separate review; contains model, search, test and hierarchical SPF changes. |
| `copilot/p0-repository-stabilization` | `99f3b1ab0d535da802cc27e078e7bbaf024a0697` | 0 | Retain; identical to baseline at audit time. |
| `copilot/reconcile-main-and-master` | `951cce8de7e64dc1773918d36b482f4e534119b9` | 1 | Retain migration working branch; this snapshot precedes the migration changes. |

The ten commits unique to `claude/tender-cerf-xdw4r9` are `3d633b6`,
`2851724`, `ba85455`, `5e669b4`, `68cc2bf`, `8083604`, `b95f7a6`,
`796fd02`, `617397c`, and `6647cb3`. Archive here means the existing
branch is retained in place, not that it has been reviewed or merged. No
branch was deleted or newly created for this audit.

## Manual completion

1. Re-fetch all branches, repeat the comparisons against the current tips,
   and review any new commits. Review the unique `main` version change and
   the two archived branches separately; integrate desired work through
   reviewed PRs or cherry-picks and keep the original refs until resolved.
2. Before integration, review and retarget this PR to `main` if necessary.
   Resolve conflicts without discarding verified package work. Use a merge
   commit (not squash or rebase) so the verified `master` ancestry remains
   reachable from `main`. Verify the resulting tree and run the checks.
3. Confirm `git merge-base --is-ancestor <current-master-sha> <current-main-sha>`
   succeeds, after re-fetching both refs. If master moved, review its new
   commits and reconcile them first. This establishes that master has no
   commits missing from main; it does not review other archived work.
4. The PyPI workflow builds and verifies on pushes to `main`; pushes made
   with `GITHUB_TOKEN` do not start a new run. The `publish` job is conditional
   on a manual `workflow_dispatch` from `main`.
   Its `build` job builds and uploads the artifact; `verify-artifact`
   downloads and checks the wheel, sdist and version files; on a manual run
   the `publish` job then waits for approval from the `pypi` environment.
   Reject the deployment for a build-only handoff test. If `main` advances
   while a run waits for approval, that run stops before the bump; re-run the
   latest workflow instead. A normal push or the migration merge cannot
   release; dispatch only after review. Do not add a skip marker to a normal
   push that must run CMF. Decide on a reviewed release process
   compatible with branch protection before enabling it; requiring PRs or
   status checks without an appropriate release process will block the
   publish job's direct version push.
5. Once migration and CI are verified, set `main` as the default branch in
   GitHub settings. Protect `main`, require pull requests and the
   `CMF tests / cmf-tests (3.12)` check (confirm its exact displayed name in
   GitHub), and restrict direct pushes and force pushes. The publish job pushes
   its version bump directly with the default `GITHUB_TOKEN`; GitHub suppresses
   workflow runs for pushes made with that token, and the token cannot bypass
   protection. Before enabling these rules, either configure a ruleset with a
   dedicated GitHub App token (the job must mint and use that token instead of
   `GITHUB_TOKEN`), or change the bump to a pull request
   (the required check now runs on it); otherwise the push will be rejected.
   Confirm the rule applies to the
   intended actors and that checks appear on a test PR.

No default-branch or protection settings are changed by this migration PR.
