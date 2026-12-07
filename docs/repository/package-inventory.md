# MetaCount package inventory

Snapshot: 2026-12-07, package version `1.0.227`, repository checkout at
`/home/runner/work/MetaCount/MetaCount`. This is a read-only forensic inventory:
no production source, estimator, objective, optimizer, RNG behavior, default,
public API, or numerical result was changed. The only repository change is
this report.

## Classification key

| Class | Meaning in this inventory |
|---|---|
| `CANONICAL` | Current maintained implementation or an actively used launcher. |
| `DUPLICATE` | A compatibility forwarder or a copied implementation that overlaps canonical source. |
| `LEGACY_WITH_UNIQUE_CODE` | Historical implementation with independent code that is not proven redundant. |
| `LEGACY_REDUNDANT` | Historical/generated copy with a demonstrated newer source or no independent implementation. |
| `PATCH_PENDING_MERGE` | A patch awaiting integration. No tracked `.patch` or `.rej` files were found. |
| `TEST` | Test code, including test modules accidentally resident under the import package. |
| `TEST_FIXTURE` | Data or harness used for a test/reproduction rather than runtime package behavior. |
| `EXAMPLE` | Tutorial, demonstration, or user-facing sample. |
| `RESEARCH` | Exploratory, paper, domain-analysis, or scratch code/data. |
| `GENERATED` | Generated distribution, environment, presentation, or result output. |
| `BUILD_ARTIFACT` | Build output or an installed/build tree. |
| `UNCERTAIN` | Evidence is insufficient to safely delete or reclassify. Preserve it. |

## Repository source map

| Location | Classification | Findings |
|---|---|---|
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/*.py` | `CANONICAL`, with the exceptions below | Main importable package source: model, search, fitting, CMF, survival, duration, and support modules. The active package is the outer directory, not the nested mirror. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/main_hpc.py`, `/home/runner/work/MetaCount/MetaCount/metacountregressor/experiment_package.py` | `CANONICAL` | Main estimator/model workflow; `experiment_package.py` imports the patch module and applies its extension during import. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/main_hpc_lc_patch.py` | `CANONICAL` | Active latent-class extension, not a pending patch. It reuses and replaces selected `main_hpc` APIs, including model specification/data construction, likelihood, and EM entry points. It has callers in package workflows, launch/analysis scripts, tests, and HPC/research runners. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/solv_meta_new.py` | `RESEARCH` / `UNCERTAIN` | 74-line experimental JAX Poisson/NB2 objective and `CleanCountModel` with a BFGS `fit`; no repository caller/import was found. Keep pending an API/ownership decision. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/metacountregressor/*.py` | `DUPLICATE` compatibility layer | 18 same-name outer/nested Python modules were compared at declaration level. Most nested modules are compatibility forwarders using `_canonical_module`, `__getattr__`, and `__dir__`, rather than a second full implementation; the nested `__init__.py` is a lazy export facade and `_version.py` is version metadata. The nested package and its resources are intentionally included by current packaging configuration; do not remove based on visual duplication alone. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/metacountregressor/data/Ex-16-3.csv` | `TEST_FIXTURE` / runtime sample data | Used by the package's sample-data loader as a fallback and included in both built distributions. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/metacountregressor/templates/` | `EXAMPLE` | Six tutorial notebooks; included in built distributions. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/metacountregressor/scripts/` | `RESEARCH` / `UNCERTAIN` | A nested report-generation script variant. Its SHA differs from the same-named outer generator, and functional equivalence was not established; preserve. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/copilot/` | `CANONICAL` | Active package subpackage with CLI and Delphos workflows. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/tests/` | `TEST` | 16 test modules. They are outside root pytest's configured `testpaths` and are not run by an unqualified root pytest invocation. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/test_*.py` | `TEST` | Eight package-root test/benchmark scripts, not part of root pytest's configured collection. The wheel currently ships them as importable package modules. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/examples/` | `EXAMPLE` | Five example scripts. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/legacy_old_do_not_use/` | `LEGACY_WITH_UNIQUE_CODE` | Eleven older implementations/runners (including `jax_engine*.py`, `main_hpc_new.py`, and `main_hpc_refactor.py`). Their historical code is not proven redundant with the current API; preserve for a separately reviewed migration. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/build/lib/` | `BUILD_ARTIFACT` / `LEGACY_REDUNDANT` | 60 Python files from an older package build. This tree includes an older `main_hpc_lc_patch.py` and is explicitly excluded from the current wheel by `pyproject.toml`. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/application_gui/dist/` | `GENERATED` / `UNCERTAIN` | Bundled GUI distribution content (5,000+ files in the checkout). The wheel includes six Python files from this area, including two vendored IPython extension tests. GUI ownership and runtime need were not established; preserve. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/Re_ CMF/*.py` | `RESEARCH` / `UNCERTAIN` | Six dataset analysis/plot/fit scripts. Their adjacent CSV/XLSX inputs are present in the checkout but not included beside them in the wheel; some scripts also contain absolute developer-machine paths. They are not demonstrated core runtime dependencies. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/data/` | `TEST_FIXTURE` / `EXAMPLE` / `UNCERTAIN` | Dataset collection, including public examples and research inputs. The wheel includes the configured CSV data, but this directory also contains non-CSV material not covered by the current package-data patterns. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/scripts/` | `EXAMPLE` / `RESEARCH` | Asset/report generation and utility scripts; distinguish these source generators from generated presentation and result files. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/hpc_jobs/`, `/home/runner/work/MetaCount/MetaCount/metacountregressor/hpc_ready/` | `EXAMPLE` / `RESEARCH` / `TEST_FIXTURE` | HPC runners, job files, and associated input/results; retain as operational research material pending owner review. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/metajax/` | `RESEARCH` / `UNCERTAIN` | Separate nested packaging project with its own `pyproject.toml`/`setup.py`; not the root package configuration audited for the wheel above. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/results/`, `/home/runner/work/MetaCount/MetaCount/metacountregressor/test_results_output/` | `GENERATED` | Model/search output trees, not canonical Python source. |
| `/home/runner/work/MetaCount/MetaCount/metacountregressor/backups/` | `GENERATED` / `UNCERTAIN` | One dated Quarto slide backup; no Python source. |
| `/home/runner/work/MetaCount/MetaCount/legacy_old_do_not_use/` | — | No root-level directory by this name; the legacy directory is inside the package, as listed above. |
| `/home/runner/work/MetaCount/MetaCount/old/` | `RESEARCH` / `TEST_FIXTURE` | Nine historical data/plot files and no Python source. |
| `/home/runner/work/MetaCount/MetaCount/0/` | `GENERATED` | Two CSV logs and no Python source. No `/metacountregressor/0/` directory exists. |
| `/home/runner/work/MetaCount/MetaCount/test_code/` | `RESEARCH` / `TEST_FIXTURE` | Five Python scratch/data-generation scripts, notebooks, R code, and datasets; no pytest-style `test_*.py` modules. |
| `/home/runner/work/MetaCount/MetaCount/test_code_for_package/` | `RESEARCH` / `TEST_FIXTURE` | Nine R/notebook files and no Python source. |
| `/home/runner/work/MetaCount/MetaCount/ERRORS_INSPECT/` | `TEST_FIXTURE` / `BUILD_ARTIFACT` / `UNCERTAIN` | One HPC reproduction/runner Python file plus a compiled `.o` file; neither is an importable package module. Preserve until the reproduction's owner confirms it is obsolete. |
| `/home/runner/work/MetaCount/MetaCount/EB_code/`, `/home/runner/work/MetaCount/MetaCount/RChoice/`, `/home/runner/work/MetaCount/MetaCount/Parking analysis/` | `RESEARCH` / `TEST_FIXTURE` | Independent Bayesian, R-choice, and parking-model research assets; not part of the Python distribution. |
| `/home/runner/work/MetaCount/MetaCount/batch_pbs/` | `EXAMPLE` / `RESEARCH` | HPC batch scripts and one runner; not part of the installable package. |
| `/home/runner/work/MetaCount/MetaCount/dist_copilot/` | `BUILD_ARTIFACT` / `DUPLICATE` / `GENERATED` | 332 staged/copied Python files across 3,980 files overall, two historical wheels (versions 1.0.214 and 1.0.218), an install-test tree, and a Windows-style site-packages prefix. The two environment trees contain copied modules and tests, not authoritative source. |
| `/home/runner/work/MetaCount/MetaCount/run_lc_patch.py`, `/home/runner/work/MetaCount/MetaCount/analyze_lc_classes.py` | `CANONICAL` support/analysis scripts | Both import and call the active latent-class patch APIs. They are evidence that `main_hpc_lc_patch.py` is in use, despite the word “patch” in its filename. |
| Other root Python files (`inspect_jobs.py`, `verify_hpc.py`, `run_package.py`, `submit_lc_jobs.py`, conversion/version helpers) | `RESEARCH` / `EXAMPLE` / `UNCERTAIN` | Operational and maintenance helpers. No evidence makes them package runtime modules; preserve until individually reviewed. |

No tracked `.patch` or `.rej` file was found, so there is no identified
`PATCH_PENDING_MERGE` content. The active latent-class extension is integrated
code, not a pending merge artifact.

### Duplicate and caller comparison

- The working `/home/runner/work/MetaCount/MetaCount/metacountregressor/main_hpc_lc_patch.py`
  has SHA-256 `3921c0f56ea29318d1fcf1783adfd1050fab938800b18e5b14f6e1cd7c50aa52`.
  The staged copies under both `/home/runner/work/MetaCount/MetaCount/dist_copilot/`
  trees are the same older file (SHA-256
  `c1c7dd5d5906fd5c94571b369217972c9666e9b5d579ed95979d0aebf8f6b95c`); the
  `/home/runner/work/MetaCount/MetaCount/metacountregressor/build/lib/` copy is
  another divergent revision (`42c38e7007fc576f2162a3c728bb67d46f02b4e4397ed19d919049555ebc153a`).
  These are not safe replacements for current source.
- The source and both staged `solv_meta_new.py` copies are byte-identical
  (SHA-256 `8652fffcce4abf31968ac43ab5de23daf0906f4a397b22521648a73796f8a765`).
  Its two top-level API declarations are `loglik_gradient_clean` and
  `CleanCountModel`; unlike the patch module, no in-repository caller was found.
- `main_hpc_lc_patch.py` is imported by `experiment_package.py`,
  `adaptive_search.py`, `gse_lc_washington.py`, `survival_models.py`, scripts,
  and tests. Importing `experiment_package.py` applies the patch to `main_hpc`;
  import order and module path therefore matter. Preserve the active module and
  verify its callers before any refactor.
- `main_hpc_lc_patch.py` and `solv_meta_new.py` are distinct modules with
  different declaration surfaces and purposes. The latter is not a duplicate
  estimator implementation suitable for replacing the former.

## Tests and import-path checks

Root `/home/runner/work/MetaCount/MetaCount/pyproject.toml` configures pytest
with `testpaths = ["tests"]` and `python_files = ["test_*.py"]`. This selects 26
root tests in `/home/runner/work/MetaCount/MetaCount/tests/`. The directory also
has four Python files not matching that pattern (`test.py`, two benchmark
scripts, and `demo_full_workflow.py`). Outside normal root collection are 16
tests in the package's own `tests/`, eight package-root `test_*.py` scripts,
two tests in the bundled GUI tree, and copied tests in `dist_copilot`. The
package's separate `/home/runner/work/MetaCount/MetaCount/metacountregressor/pytest.ini`
also sets `testpaths = tests` when pytest is run from that package directory;
it does not affect a root invocation.

The GitHub workflow
`/home/runner/work/MetaCount/MetaCount/.github/workflows/cmf-tests.yml`
explicitly runs ten selected files from the root `tests/` tree, not the full
26-file default root collection or the nested package test tree.

**Baseline result:** attempted `pytest` and `python -m pytest`; neither could
run because pytest is not installed (`pytest: command not found` /
`No module named pytest`). Thus there is no local pass/fail baseline. The
declared `[dev]` extra includes pytest, but it was not installed just for this
documentation-only audit. Separately, GitHub Actions run
[47759451548](https://github.com/zahern/MetaCount/actions/runs/47759451548)
reported 99 passed and 3 failed on commit `46f4b817`; the failures were one
forbidden-pair case and two tier-restriction cases receiving `ValueError`
because a `LENGTH` column was missing for `offset_mode='log_length'`. This is
historical CI context, not a test run of this inventory snapshot.

Import resolution was checked at package and module-spec level (without
executing dependency-heavy estimator modules):

| Mode | `metacountregressor` resolves to | Module specs found |
|---|---|---|
| Repository checkout | `/home/runner/work/MetaCount/MetaCount/metacountregressor/__init__.py` | Outer `main_hpc`, `main_hpc_lc_patch`, `solv_meta_new`; nested compatibility `metacountregressor.main_hpc` |
| Editable install (`pip install --no-deps --no-build-isolation -e .` in an isolated venv) | `/home/runner/work/MetaCount/MetaCount/metacountregressor/__init__.py` | Same four module paths resolve under the source tree |
| Clean wheel install (`pip install --no-deps --target ...` from the generated wheel) | Installed `.../metacountregressor/__init__.py` | Same four module paths resolve from the installed wheel |

The package root and module specs resolve consistently. Executing model modules
was not possible in this environment because runtime dependencies such as
NumPy and JAX are absent; import-path resolution is not an estimator test.

## Distribution inspection

The standard `python -m build` frontend was unavailable (`No module named
build`). Used installed setuptools/pip entry points instead, writing artifacts
outside the checkout:

```text
python -m pip wheel --no-deps --no-build-isolation --wheel-dir /tmp/metacount-package-audit .
python setup.py sdist --dist-dir /tmp/metacount-package-audit
```

Both completed for version `1.0.227`:

| Artifact | Size | Archive members | Observations |
|---|---:|---:|---|
| `metacountregressor-1.0.227-py3-none-any.whl` | 5,752,314 bytes | 207 | Includes 19 CSVs, six templates, and six example files; excludes `metacountregressor/build/`. |
| `metacountregressor-1.0.227.tar.gz` | 5,694,632 bytes | 270 | Includes source and test trees plus generated distribution content; no stale `metacountregressor/build/` files. |

**Packaged material to review:** the wheel contains 16 nested package test
modules, eight package-root test modules, 11 `legacy_old_do_not_use` Python
files, and six files from `application_gui/dist` (including two IPython test
modules). The sdist includes the root test files and nested package tests.
These are not needed to import the canonical package and appear to be
accidentally packaged or intentionally retained test/legacy material; confirm
ownership before changing package discovery. The nested compatibility shims,
CSV sample, and notebooks are deliberately packaged by the current
configuration and must not be dropped without replacing their compatibility
and resource behavior.

**Runtime-file assessment:** no missing resource was found for the
`sample_data.py` Example 16-3 fallback: its CSV is present in the wheel.
However, the six `/home/runner/work/MetaCount/MetaCount/metacountregressor/Re_ CMF/*.py`
research scripts are included in the wheel without their neighboring source
datasets (for example `Ex-16-3.csv`, `rural_int.xlsx`, and
`Stage5A_1848_All_Initial_Columns.xlsx`). Those scripts are therefore not
self-contained from a wheel install; because they are not demonstrated core
runtime APIs, classify their intended distribution as `UNCERTAIN`, not as a
missing canonical runtime dependency. Broad non-CSV datasets under the outer
`data/` directory likewise are not covered by the explicit package-data CSV
patterns and need a use-by-use decision.

Packaging rules are in `/home/runner/work/MetaCount/MetaCount/pyproject.toml`
and `/home/runner/work/MetaCount/MetaCount/MANIFEST.in`. The wheel explicitly
excludes the stale `build/` package tree but discovers the nested package and
uses `include-package-data = true`; it does not explicitly exclude the
test/legacy trees. The sdist manifest includes the nested CSV/templates,
outer CSVs, and examples, but also inherits tracked source and other package
content.

## Safe-removal candidates for a separate cleanup PR

No source was deleted for this inventory. The following are the strongest
non-production cleanup candidates, subject to confirming that none is used as
a release artifact or deployment input:

1. `/home/runner/work/MetaCount/MetaCount/metacountregressor/build/` — 60
   copied Python files from a stale build; the current wheel excludes it, and
   the copy of the active patch is demonstrably older.
2. `/home/runner/work/MetaCount/MetaCount/dist_copilot/install_test/` and
   `/home/runner/work/MetaCount/MetaCount/dist_copilot/prefix/` — installed
   package/environment snapshots with copied code and tests. Keep only if
   there is a documented release-validation workflow depending on them.
3. `/home/runner/work/MetaCount/MetaCount/dist_copilot/metacountregressor-1.0.214-py3-none-any.whl`
   and `/home/runner/work/MetaCount/MetaCount/dist_copilot/metacountregressor-1.0.218-py3-none-any.whl`
   — historical built wheels, not source. Retain only if the repository
   intentionally versions distribution artifacts.
4. `/home/runner/work/MetaCount/MetaCount/metacountregressor/dist/` — nine
   generated distribution files. Confirm no release handoff depends on them.

The following are **not** safe deletion candidates based on this evidence:
the nested compatibility package/data/templates, active `main_hpc_lc_patch.py`,
legacy implementations, `solv_meta_new.py`, `old/`, `0/`, research and fixture
data, `ERRORS_INSPECT/`, or the GUI distribution. For code with no in-repository
caller, “unused here” does not establish that it is not part of an external
workflow or public API. A future packaging-only PR can separately propose
excluding tests and legacy code from the wheel after confirming install
expectations and adding appropriate distribution checks.
