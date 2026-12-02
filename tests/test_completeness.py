"""scripts/g3_completeness.py: conta só arquivos, nunca os abre."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "g3_completeness.py"
spec_ = importlib.util.spec_from_file_location("g3_completeness", SCRIPT)
gc = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(gc)

SPEC = {"name": "toy", "out": "results/toy", "cells": [
    {"problems": ["p1", "p2"], "algos": ["bon"], "replays": ["none"], "seeds": [1, 2]},
    {"problems": ["p1", "p2"], "algos": ["ppo"], "replays": ["none", "elite"], "seeds": [1, 2]},
]}


def touch(root, rel, text="NÃO É JSON: o script não pode abrir este arquivo"):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_expected_cells_names_arms_like_the_campaign():
    cells = gc.expected_cells(SPEC)
    assert list(cells) == ["p1", "p2"]
    assert cells["p1"] == {"bon": [1, 2], "ppo": [1, 2], "ppo+elite": [1, 2]}


def test_counts_complete_problems_without_reading_files(tmp_path):
    for arm in ("bon", "ppo", "ppo+elite"):
        for seed in (1, 2):
            touch(tmp_path, f"results/toy/p1/{arm}/seed_{seed}.json")
    touch(tmp_path, "results/toy/p2/bon/seed_1.json")
    touch(tmp_path, "results/toy/p2/ppo/seed_2.failed.json")
    touch(tmp_path, "results/toy/p2/ppo/seed_99.json")          # seed fora da campanha: ignorada
    s = gc.scan(SPEC, tmp_path, costs={"bon": 1.0, "ppo": 2.0, "ppo+elite": 3.0})
    assert s["runs_done"] == 7 and s["runs_total"] == 12
    assert s["complete"] == ["p1"] and s["problems_complete"] == 1
    p2 = s["problems"][1]
    assert p2["missing"] == {"bon": [2], "ppo": [1, 2], "ppo+elite": [1, 2]}
    assert p2["cu_to_close"] == pytest.approx(1 * 1.0 + 2 * 2.0 + 2 * 3.0)
    assert s["failed_files"] == ["results/toy/p2/ppo/seed_2.failed.json"]


def test_unknown_arm_cost_is_flagged(tmp_path):
    spec = {"name": "t", "out": "r", "cells": [
        {"problems": ["p"], "algos": ["grpo"], "replays": ["none"], "seeds": [1]}]}
    s = gc.scan(spec, tmp_path)
    assert s["arms_without_cost"] == ["grpo"] and "AVISO" in gc.report(s)


def test_cli_writes_json(tmp_path, capsys):
    (tmp_path / "campaigns").mkdir()
    (tmp_path / "campaigns" / "toy.json").write_text(json.dumps(SPEC))
    out = tmp_path / "s.json"
    assert gc.main(["campaigns/toy.json", "--root", str(tmp_path), "--json", str(out),
                    "--cost", "ppo=5"]) == 0
    assert "0/2 problemas completos" in capsys.readouterr().out
    assert json.loads(out.read_text())["costs_cu_per_run"]["ppo"] == 5.0
