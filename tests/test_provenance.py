"""Árvore suja: código conta, resultados versionados não (regressão do G3, 2026-11-29)."""
import subprocess

import pytest

from seriguela.provenance import git_state


def _git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    for rel, text in {"seriguela/core.py": "x = 1\n", "README.md": "r\n",
                      "results/v3/camp/campaign_status.json": "{}\n",
                      "outputs/report.md": "o\n"}.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return tmp_path


def test_clean_tree(repo):
    assert git_state(repo)[1] is False


def test_tracked_results_rewritten_by_campaign_are_not_dirty(repo):
    (repo / "results/v3/camp/campaign_status.json").write_text('{"done": 1}\n')
    (repo / "results/v3/camp/seed_1.json").write_text("{}\n")
    (repo / "outputs/report.md").write_text("novo\n")
    assert git_state(repo)[1] is False


def test_modified_package_file_is_dirty(repo):
    (repo / "seriguela/core.py").write_text("x = 2\n")
    assert git_state(repo)[1] is True


def test_new_file_in_package_is_dirty(repo):
    (repo / "seriguela/extra.py").write_text("y = 1\n")
    assert git_state(repo)[1] is True


def test_modified_tracked_file_outside_data_dirs_is_dirty(repo):
    (repo / "README.md").write_text("mudou\n")
    assert git_state(repo)[1] is True
