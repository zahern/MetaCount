#!/usr/bin/env bash
# Create a virtual environment, install MetaCount and check the result.
# See docs/installation.md. Never changes the Python it is started with.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash scripts/setup.sh [--dev] [--extras a,b] [--venv PATH] [--smoke]

  --dev          editable install, with the "dev" extra
  --extras a,b   extras declared in pyproject.toml, comma separated
  --venv PATH    environment to create or reuse (default: .venv in the repository)
  --smoke        also fit a small NB2 model at the end

Set PYTHON to choose the interpreter: PYTHON=/path/to/python3.12 bash scripts/setup.sh
USAGE
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base_python=${PYTHON:-python3}
venv="$root/.venv"
extras=""
dev=0
smoke=0

while [ $# -gt 0 ]; do
    case "$1" in
        --dev) dev=1 ;;
        --smoke) smoke=1 ;;
        --extras) [ $# -ge 2 ] || die "--extras needs a value"; extras=$2; shift ;;
        --venv) [ $# -ge 2 ] || die "--venv needs a value"; venv=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; die "unknown option: $1" ;;
    esac
    shift
done
if [ "$dev" = 1 ]; then
    case ",$extras," in *,dev,*) ;; *) extras="dev${extras:+,$extras}" ;; esac
fi
case "$venv" in /*) ;; *) venv="$PWD/$venv" ;; esac

command -v "$base_python" >/dev/null 2>&1 ||
    die "Python not found: $base_python. Set PYTHON to a Python executable."
# Print the version of Python $1, or stop with message $2 if it does not fit.
check() {
    code=0
    "$1" "$root/scripts/check_python.py" --pyproject "$root/pyproject.toml" --extras "$extras" ||
        code=$?
    [ "$code" != 3 ] || die "Correct --extras and try again."
    [ "$code" = 0 ] || die "$2"
}

# Information only: login nodes often have no GPU, and none is needed.
for tool in nvidia-smi qsub sbatch; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "Found $tool: $(command -v "$tool")"
    fi
done

venv_python="$venv/bin/python"
if [ -e "$venv" ]; then
    # An existing environment is used only if it fits; it is never changed
    # or deleted to make it fit.
    remedy="Move or delete it, or pass --venv with another path."
    [ -f "$venv/pyvenv.cfg" ] || die "$venv exists but is not a virtual environment. $remedy"
    "$venv_python" -c "" >/dev/null 2>&1 || die "The Python in $venv does not run. $remedy"
    venv_version=$(check "$venv_python" "$venv cannot be used. $remedy")
    "$venv_python" -m pip --version >/dev/null 2>&1 ||
        die "$venv is incomplete: it has no pip. $remedy"
    if [ -n "${PYTHON:-}" ]; then
        version=$(check "$base_python" "Choose another Python with PYTHON.")
        [ "$version" = "$venv_version" ] ||
            die "$venv has Python $venv_version but PYTHON is $version. $remedy"
    fi
    echo "Using existing environment $venv (Python $venv_version)"
else
    version=$(check "$base_python" "Choose another Python with PYTHON.")
    echo "Creating $venv with Python $version"
    "$base_python" -m venv "$venv" ||
        die "Could not create $venv. On Debian and Ubuntu, install python3-venv. Delete $venv before trying again."
fi

target=".${extras:+[$extras]}"
cd "$root"
"$venv_python" -m pip install --upgrade pip || die "Upgrading pip failed."
if [ "$dev" = 1 ]; then
    "$venv_python" -m pip install --editable "$target" || die "pip install failed."
else
    "$venv_python" -m pip install "$target" || die "pip install failed."
fi
"$venv_python" -m pip check || die "pip check found conflicting packages."

set -- --strict
[ "$smoke" = 0 ] || set -- "$@" --smoke
old_ifs=$IFS
IFS=,
for extra in $extras; do
    set -- "$@" --extra "$extra"
done
IFS=$old_ifs
# From outside the repository, so that the installed copy is what is checked.
cd "$venv"
"$venv_python" -m metacountregressor.doctor "$@" || die "The installation check failed."

echo "Done. Activate the environment with: source \"$venv/bin/activate\""
