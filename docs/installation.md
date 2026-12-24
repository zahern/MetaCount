# Installation

MetaCount needs Python 3.10 or later. To use the published package:

```bash
python -m pip install metacountregressor
python -m metacountregressor.doctor --smoke
```

The doctor is included in releases after 1.0.229.

## From a clone

The setup scripts create a virtual environment, install MetaCount into it and
check the result. They do not change the Python they are started with.

Windows:

```powershell
.\scripts\setup.ps1
```

Linux and HPC:

```bash
bash scripts/setup.sh
```

| Purpose | `setup.ps1` | `setup.sh` |
| --- | --- | --- |
| Choose the Python | `-PythonExecutable 'C:\My Python\python.exe'` | `PYTHON=/path/to/python3.12` before the command |
| Use the Windows launcher | `-PythonExecutable py -PythonArguments '-3.12'` | |
| Editable install with the `dev` extra | `-Dev` | `--dev` |
| Add extras from `pyproject.toml` | `-Extras bayesian,gis` | `--extras bayesian,gis` |
| Put the environment elsewhere (default `.venv`) | `-VenvPath D:\envs\mc` | `--venv ~/envs/mc` |
| Fit a small NB2 model at the end | `-Smoke` | `--smoke` |

If the environment already exists, it is reused only when it works and its
Python version fits. Otherwise the script stops and says why. It never deletes
an environment.

## Checking an installation

```bash
python -m metacountregressor.doctor
```

Run this from outside the clone. Inside it, Python imports the source folder
instead of the installed copy, and the doctor warns about that.

It checks the Python version, every dependency declared by the installed
package, and a small JAX computation, and it reports the JAX backend, devices
and precision. It changes nothing.

| Option | Effect |
| --- | --- |
| `--strict` | Fail, instead of warn, if JAX runs without double precision (x64) |
| `--smoke` | Also fit a small model with the NB2 estimator |
| `--extra NAME` | Also check the dependencies of an extra; can be repeated |

The exit code is 0 if everything passes, 1 if a check fails and 2 for a wrong
option, so it can be used in job scripts.

| Report | Meaning | What to do |
| --- | --- | --- |
| `NOT INSTALLED` | The package is absent | Install MetaCount again |
| `WRONG VERSION` | The version is outside the declared range | `python -m pip install --upgrade metacountregressor` |
| `INSTALLED BUT BROKEN` | It is present, but importing it fails | `python -m pip install --force-reinstall --no-cache-dir NAME` |
| `killed by SIGILL` | The package was built for a newer CPU | Install and run on a node with a newer CPU |

## HPC

Load a Python module, then run the script on a node with internet access:

```bash
module load python    # the name differs between clusters
PYTHON=python3 bash scripts/setup.sh --venv "$HOME/envs/metacount"
```

No GPU is needed, and the script does not expect one on a login node. For
NVIDIA GPUs, add `--extras gpu`.

Compute nodes can differ from the login node, so check once inside a job:

```bash
"$HOME/envs/metacount/bin/python" -m metacountregressor.doctor --strict --smoke
```

Set `JAX_PLATFORMS=cpu` to keep JAX on the CPU.

## Troubleshooting

- **`running scripts is disabled on this system`:** allow this one run with
  `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`.
- **`Could not create .venv` on Debian or Ubuntu:** install `python3-venv`,
  delete the incomplete `.venv` and try again.
