"""Unit tests for the shared release version policy."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import release_version  # noqa: E402


def _write_versions(root: Path, wheel: str, runtime: str | None = None) -> None:
    (root / "version.txt").write_text(wheel + "\n", encoding="utf-8")
    package = root / "metacountregressor"
    package.mkdir(exist_ok=True)
    (package / "_version.py").write_text(
        f'__version__ = "{runtime or wheel}"\n', encoding="utf-8"
    )


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ("git", *args), cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _release_repo(root: Path) -> str:
    """Create main at 1.0.227 and a bump branch at 1.0.228."""

    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "release@example.com")
    _git(root, "config", "user.name", "release")
    _write_versions(root, "1.0.227")
    (root / "other.txt").write_text("x\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "base")
    _git(root, "switch", "-qc", "release/v1.0.228")
    _write_versions(root, "1.0.228")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "bump")
    _git(root, "switch", "-q", "main")
    return "release/v1.0.228"


def _check(sha: str, root: Path) -> str:
    return release_version.check_release_commit(sha, root=root, main_ref="main")


def test_read_repo_version_requires_both_files(tmp_path):
    _write_versions(tmp_path, "1.0.227", runtime="1.0.226")
    with pytest.raises(release_version.ReleaseError, match="disagree"):
        release_version.read_repo_version(tmp_path)


def test_read_repo_version_rejects_non_semver(tmp_path):
    _write_versions(tmp_path, "1.0")
    with pytest.raises(release_version.ReleaseError, match="X.Y.Z"):
        release_version.read_repo_version(tmp_path)


@pytest.mark.parametrize(
    ("level", "expected"),
    [("patch", "1.0.228"), ("minor", "1.1.0"), ("major", "2.0.0")],
)
def test_prepare_bumps_both_files(tmp_path, level, expected):
    _write_versions(tmp_path, "1.0.227")
    assert (
        release_version.prepare(level, root=tmp_path, pypi_version="1.0.227")
        == expected
    )
    assert release_version.read_repo_version(tmp_path) == expected
    assert (tmp_path / "version.txt").read_text(encoding="utf-8").strip() == expected
    assert (
        '__version__ = "'
        + expected
        + '"'
        in (tmp_path / "metacountregressor/_version.py").read_text(encoding="utf-8")
    )


def test_prepare_refuses_pending_or_stale_main(tmp_path):
    _write_versions(tmp_path, "1.0.228")
    with pytest.raises(release_version.ReleaseError, match="ahead of PyPI"):
        release_version.prepare("patch", root=tmp_path, pypi_version="1.0.227")

    _write_versions(tmp_path, "1.0.226")
    with pytest.raises(release_version.ReleaseError, match="behind PyPI"):
        release_version.prepare("patch", root=tmp_path, pypi_version="1.0.227")


def test_check_publish_requires_an_unpublished_version(tmp_path):
    _write_versions(tmp_path, "1.0.228")
    assert (
        release_version.check_publish(root=tmp_path, pypi_version="1.0.227")
        == "1.0.228"
    )
    with pytest.raises(release_version.ReleaseError, match="not newer than PyPI"):
        release_version.check_publish(root=tmp_path, pypi_version="1.0.228")


def test_pypi_lookup_failure_is_fatal(monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(release_version.urllib.request, "urlopen", unavailable)
    with pytest.raises(release_version.ReleaseError, match="PyPI version lookup failed"):
        release_version.latest_pypi_version()


def test_check_release_commit_accepts_merge_commit(tmp_path):
    branch = _release_repo(tmp_path)
    _git(tmp_path, "merge", "-q", "--no-ff", branch, "-m", "Merge release")
    sha = _git(tmp_path, "rev-parse", "HEAD")
    assert _check(sha, tmp_path) == sha


def test_check_release_commit_accepts_squash_commit(tmp_path):
    branch = _release_repo(tmp_path)
    _git(tmp_path, "merge", "-q", "--squash", branch)
    _git(tmp_path, "commit", "-qm", "Release 1.0.228 (#2)")
    sha = _git(tmp_path, "rev-parse", "HEAD")
    assert _check(sha, tmp_path) == sha


def test_check_release_commit_accepts_fast_forwarded_commit(tmp_path):
    branch = _release_repo(tmp_path)
    _git(tmp_path, "merge", "-q", "--ff-only", branch)
    sha = _git(tmp_path, "rev-parse", "HEAD")
    assert _check(sha, tmp_path) == sha


def test_check_release_commit_tracks_the_latest_bump(tmp_path):
    branch = _release_repo(tmp_path)
    _git(tmp_path, "merge", "-q", "--no-ff", branch, "-m", "Merge release")
    release = _git(tmp_path, "rev-parse", "HEAD")

    # A later docs merge does not invalidate the release commit.
    (tmp_path / "docs.txt").write_text("docs\n", encoding="utf-8")
    _git(tmp_path, "add", "docs.txt")
    _git(tmp_path, "commit", "-qm", "docs")
    docs = _git(tmp_path, "rev-parse", "HEAD")
    assert _check(release, tmp_path) == release
    with pytest.raises(release_version.ReleaseError, match="not the latest"):
        _check(docs, tmp_path)

    # Once a newer version bump lands, the older bump is stale.
    _write_versions(tmp_path, "1.0.229")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "bump 1.0.229")
    newer = _git(tmp_path, "rev-parse", "HEAD")
    assert _check(newer, tmp_path) == newer
    with pytest.raises(release_version.ReleaseError, match="not the latest"):
        _check(release, tmp_path)


def test_check_release_commit_rejects_bad_or_unreachable_sha(tmp_path):
    _release_repo(tmp_path)
    with pytest.raises(release_version.ReleaseError, match="full 40-character"):
        _check("HEAD", tmp_path)

    _git(tmp_path, "switch", "-qc", "side")
    (tmp_path / "side.txt").write_text("side\n", encoding="utf-8")
    _git(tmp_path, "add", "side.txt")
    _git(tmp_path, "commit", "-qm", "side")
    side = _git(tmp_path, "rev-parse", "HEAD")
    with pytest.raises(release_version.ReleaseError, match="not reachable"):
        _check(side, tmp_path)

def test_wheel_version_reads_metadata(tmp_path):
    import zipfile

    wheel = tmp_path / "metacountregressor-1.0.227-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "metacountregressor-1.0.227.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: metacountregressor\nVersion: 1.0.227\n",
        )
    assert release_version.wheel_version(wheel) == "1.0.227"


def test_root_option_uses_the_release_tree_not_its_own_copy(tmp_path):
    """A release commit cannot redirect the checker to its own copy."""

    tool = tmp_path / "tool"
    release = tmp_path / "release"
    release.mkdir()
    (tool / "scripts").mkdir(parents=True)
    (tool / "scripts/release_version.py").write_text(
        (ROOT / "scripts/release_version.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _write_versions(release, "1.0.227")
    (release / "scripts").mkdir()
    (release / "scripts/release_version.py").write_text(
        "print('untrusted copy ran')\n", encoding="utf-8"
    )

    result = subprocess.run(
        [
            sys.executable,
            str(tool / "scripts/release_version.py"),
            "--root",
            str(release),
            "check-repo",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1.0.227"


def test_check_wheel_command_rejects_a_wrong_version(tmp_path, monkeypatch):
    import zipfile

    wheel = tmp_path / "metacountregressor-1.0.226-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "metacountregressor-1.0.226.dist-info/METADATA",
            "Metadata-Version: 2.1\nName: metacountregressor\nVersion: 1.0.226\n",
        )
    monkeypatch.setattr(
        release_version, "read_repo_version", lambda *_args, **_kwargs: "1.0.227"
    )
    assert release_version.main(["check-wheel", str(wheel)]) == 1
