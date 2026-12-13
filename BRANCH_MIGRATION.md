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
4. Releases move through two workflows, and neither writes `main` directly.
   `Prepare release` (manual dispatch) reads both version files, requires them
   to agree and to equal the PyPI version, bumps them on `release/vX.Y.Z`, and
   opens a PR with `RELEASE_TOKEN`; set it as the rollout checklist describes.
   A PR opened with `GITHUB_TOKEN` does not start CMF automatically. The PR
   runs CMF and the full-package wheel check; merge it only after both pass. If `main` is already ahead of PyPI,
   prepare refuses to bump again so no version is skipped; publish the pending
   version first.
   `Build and Publish to PyPI` builds and verifies every push to `main` without
   publishing. To release, dispatch it from `main` with `release_sha` set to the
   full SHA of the merged version-bump commit. The workflow checks out exactly
   `release_sha`, uploads the artifact it built, and never commits or pushes.

   In the publish workflow, `build` and `release-check` do not run the
   `scripts/release_version.py` file from the `release_sha` checkout. They
   export that file from the workflow revision (`github.sha`, the `main`
   commit that started the run) into `$RUNNER_TEMP/release-tool/`, then run
   it with `--root .` against the release checkout. `build` runs `check-repo`
   (both version files agree) and `check-wheel` (the built wheel matches
   `version.txt`). `release-check` runs `check-release-commit` (the SHA is
   the latest first-parent version bump on `main`) and `check-publish` (the
   version is newer than PyPI).

   When `main` has moved past `release_sha`, the exported tool is a later
   revision than the release commit, so that commit cannot weaken the
   `build` and `release-check` version checks.
   When `main` equals `release_sha`, `github.sha` is the release commit
   itself: the tool is that commit's own copy, and this separation does
   not exist. If `github.sha` does not contain the tool, the export step
   fails before the `pypi` approval and `publish` never runs. A release
   commit without the script fails at that export only when it is also the
   `main` tip; if `main` is ahead and has the script, the export succeeds
   from `main`. In that case the release still cannot publish:
   `full-package` runs the checked-out copy of the tool and must pass on
   the release commit, so it fails without the script.

   `release-check` also requires two successful check runs on `release_sha`:
   `cmf-tests (3.12)` and `full-package`. Those check runs come from the CMF
   workflow at that commit, not from the publish workflow's trusted copy.
   `full-package` runs the checked-out copy of the tool. If either check is
   missing or not `success`, the run stops before the `pypi` approval. It
   builds the wheel and sdist, runs Twine and the built-wheel version check,
   installs the wheel in a clean Python 3.11 environment outside the checkout,
   and runs `scripts/verify_installed_package.py` for count, CMF, duration,
   linear, Tobit, survival, multivariate, latent-class, Bayesian and HPC
   imports. It uploads the `package` artifact; the CMF job uploads the
   `test-report`.

   CMF runs on every pull request and on every push to `main`; another branch
   runs it only through its pull request.

   If you dispatch before the post-merge CMF and full-package runs finish,
   `release-check` fails; wait, then re-dispatch. A push to `main` is not
   cancelled by a later push, so the post-merge run can finish and
   `release-check` can read it. If a check failed, re-run it for `release_sha`,
   then re-dispatch. If publishing fails after merge, do not prepare another
   bump: `main` is still the pending version, so re-dispatch with the same
   `release_sha`. Do not add a skip marker to a normal push that must run CMF.
5. Once these workflows are verified on `main`, add the `main` ruleset from
   the rollout checklist below. Do not add a bypass for the release workflows:
   the version bump must arrive through its PR, and the publish workflow has no
   repository write access. Confirm the rule applies to the intended actors and
   that checks appear on a test PR.

No default-branch or protection settings are changed by this migration PR.
The rollout below is manual and starts only after this PR merges.

## Rollout checklist

### 1. Set the `RELEASE_TOKEN` secret

- [ ] Create a fine-grained personal access token owned by an account with
      write access to this repository, scoped to **Only select repositories ->
      zahern/MetaCount**.
- [ ] Grant exactly **Contents: Read and write** and **Pull requests: Read and
      write**. These cover the checkout, the push of `release/vX.Y.Z`, and
      `gh pr create`; no `Actions`, `Workflows`, or `Administration` permission
      is needed (`Metadata: Read` is implicit).
- [ ] Add it as the Actions **repository** secret `RELEASE_TOKEN` (Settings ->
      Secrets and variables -> Actions); the prepare job has no environment,
      so an environment secret would not reach it. Use a fine-grained PAT with
      a valid expiry. An empty secret stops at "Require RELEASE_TOKEN";
      missing scopes fail at checkout, the branch push, or `gh pr create`.

> **Current state (2026-12-13):** `RELEASE_TOKEN` holds this account's `gh`
> login token (`gho_...`), not a repo-scoped fine-grained token. It was set
> to open PR #34. That token can reach every repository the account can
> access and can edit workflows.
>
> To replace it, create the fine-grained token above and run
> `gh secret set RELEASE_TOKEN --repo zahern/MetaCount`, then paste the
> value. The secret name does not change, so no workflow edit is needed.
> PR #34 already uses `release/v1.0.228`, so confirm the new secret on the
> next bump, after #34 merges.
>
> To revoke the old token, go to GitHub -> Settings -> Applications ->
> **Authorized OAuth Apps** -> **GitHub CLI** -> **Revoke access**. This
> signs out `gh` for the account on every machine, so run `gh auth login`
> again. Revoke only after the new secret works; until then the secret
> holds this same token, so revoking it would break the next prepare run.

### 2. Prepare and merge one bump

`release-check` needs a real merged bump, and `prepare` needs `main` to match
PyPI (1.0.227 at audit time).

- [ ] Actions -> **Prepare release** -> **Run workflow**, branch `main`, level
      `patch`. The run must push only `release/vX.Y.Z`, open `Release X.Y.Z`
      against `main`, and change only `version.txt` and
      `metacountregressor/_version.py`.
- [ ] Confirm the PR shows `cmf-tests (3.12)` and `full-package` and that both pass, then merge it with a
      merge commit or squash; never push directly to `main`. Do not add a
      `[skip ci]`-style marker to the bump or merge commit.
- [ ] Fetch, then read the SHA exactly as `release-check` will:

      ```bash
      git fetch --no-tags origin main:refs/remotes/origin/main
      git log --first-parent -1 --format=%H origin/main -- \
        version.txt metacountregressor/_version.py
      ```

      Wait for `cmf-tests (3.12)` and `full-package` to succeed on it: wait if
      either is still running, and re-run the failed workflow jobs for that
      SHA.

### 3. Build-only dispatch

- [ ] Confirm `pypi` requires a reviewer and the dispatcher can approve: the
      reviewer list includes them with **Prevent self-review** off, or includes
      a second reviewer. Do not bypass the environment as an administrator.
- [ ] If no reviewer exists, add one before continuing; this test must never
      run without an approval gate.
- [ ] Actions -> **Build and Publish to PyPI** -> **Run workflow**, branch
      `main`, `release_sha` = the full 40-character SHA from step 2. CLI:
      `gh workflow run "Build and Publish to PyPI" --ref main -f release_sha='<sha>'`
- [ ] Confirm `build` checks out `<sha>`, `verify-artifact` passes, and
      `release-check` passes. `build` and `release-check` run the version
      checks from the workflow revision's copy with `--root .`.
      `release-check` requires
      `<sha>` to be the latest first-parent commit on `main` touching either
      version file, `cmf-tests (3.12)` and `full-package` to be `success` on
      `<sha>`, and the version to be newer than PyPI.
- [ ] Confirm `publish` is waiting for approval on `pypi`, then **Review
      deployments** -> select `pypi` -> **Reject**. A rejected run is the
      expected result of this test.
- [ ] Confirm no PyPI upload and no repository write: PyPI's JSON still
      reports the previous version, and `git ls-remote origin` is unchanged
      from just before the dispatch (no new commit, tag, or branch). `publish`
      has no checkout and only `contents: read`.
- [ ] Confirm the `Build and Publish to PyPI` run for a normal push to `main`
      has successful `build` and `verify-artifact` jobs and skipped
      `release-check` and `publish` jobs.

After the test, re-dispatch the same `<sha>` and approve `pypi` to release; do
not prepare another bump (`main` is already newer than PyPI).

### 4. `main` ruleset

Add this last, after steps 1-3 behave as expected, so a broken workflow is not
locked in.

- [ ] Settings -> Rules -> Rulesets -> **New ruleset** -> **New branch
      ruleset**; name it `main`. `main` is already the default branch; leave
      Settings -> General unchanged.
- [ ] Set **Enforcement status: Active** and leave the **Bypass list empty**.
      Do not bypass for the release workflows or your account: the bump must
      merge through its PR, and publishing has no repository write access.
- [ ] Target branches: **Add a target** -> **Include by pattern** -> `main`.
- [ ] Enable **Restrict deletions** and **Block force pushes**.
- [ ] Enable **Require a pull request before merging** with **Required
      approvals: 0**. Do not set 1 unless a second maintainer will review;
      GitHub does not count self-approval, so 1 would block a solo maintainer.
- [ ] Leave **Require linear history** off; it forbids the merge commits that
      the migration and release flow allow.
- [ ] Enable **Require status checks to pass**, add `cmf-tests (3.12)` and
      `full-package` from
      **GitHub Actions** (listed under `CMF tests`), and enable **Require
      branches to be up to date before merging**.
- [ ] **Create**, then open a throwaway PR to `main` and confirm it shows the
      PR requirement, the `cmf-tests (3.12)` and `full-package` checks, and no bypass for your
      account.
