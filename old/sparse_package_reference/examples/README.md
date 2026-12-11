# Showcase scripts

These scripts use the real Example 16-3 crash data and the actual
`metacountregressor` evaluators.

| script | what it shows |
|---|---|
| `showcase_copilot.py` | conversational setup: profile, variable screen, add-back, constraint tiers, spec, optional RL run and diagnosis |
| `showcase_delphos.py` | the Delphos state/action/reward mechanics and expert-demonstration warm-start |
| `showcase_pretraining.py` | the fix for the cold-start caveat: multitask pretraining across related tasks, then fine-tuning, with a cold-start reference |
| `showcase_cli.ps1` | the command-line wizard in non-interactive `--auto` mode |
| `make_demo_data.py` | writes `examples/_demo_data.csv` from the bundled Example 16-3 data |

## Quick start

```powershell
# 1. No-key setup walkthrough (fast; no model fits)
python examples/showcase_copilot.py

# 2. Same walkthrough plus a 3-episode Delphos RL search
python examples/showcase_copilot.py --run --episodes 3

# 3. Delphos state/action/reward + one demonstration + 4 fine-tune episodes
python examples/showcase_delphos.py --episodes 4

# 4. Multitask pretraining vs cold start
python examples/showcase_pretraining.py --quick
python examples/showcase_pretraining.py --tasks 3 --pretrain-episodes 6 --finetune-episodes 3

# 5. CLI in one shot
powershell -ExecutionPolicy Bypass -File examples/showcase_cli.ps1
```

## Expected behaviour

* `showcase_copilot.py` prints the inferred response/ID/offset candidates,
  the variable screen (including WIDTH/SLOPE added back), the four constraint
  tiers, and the validated `ExperimentSpec`.
* `showcase_delphos.py` prints the null and linear-additive states, the
  SA-best state as an explicit term set, the canonical action sequence, the
  demonstration return, and a short fine-tuning history.
* `showcase_pretraining.py` prints the shared-policy learning history on the
  bootstrap tasks, then the pretrained + fine-tuned BIC and the cold-start
  BIC on the same target task.  The delta is the practical effect of
  pretraining at that budget.  Increase the episode counts for a more stable
  comparison.
* `showcase_cli.ps1` runs `python -m metacountregressor.copilot --auto ... --run
  --diagnose` and prints the search and diagnosis blocks.

## The cold-start caveat

The single-task agent starts with a randomly initialised Q-network and needs
many episodes.  Two fixes are implemented in `metacountregressor/copilot/delphos`:

1. **Multitask pretraining** (`metacountregressor/copilot/delphos/pretrain.py`): one shared
   DeepSet-Q policy trained across related tasks with the same variable
   catalogue, then fine-tuned on the target.  This follows the second
   Delphos paper.
2. **Expert-demonstration warm-start** (`metacountregressor/copilot/delphos/demonstrations.py`):
   encode an SA/random/AGDS best model as an action trajectory and seed the
   replay buffer with its discounted terminal return.  This is cheaper when
   only one dataset is available.

For datasets with different variable names, map them to shared concepts
before constructing the `SearchSpace`; the current multitask trainer requires
a shared catalogue.


