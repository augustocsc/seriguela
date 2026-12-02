import argparse

import numpy as np

import pytest

from conftest import make_policy
from seriguela import canary


def args():
    return argparse.Namespace(problem="toy", seed=0, steps=3, batch=32, update_mb=32, model="x", allow_dirty=True)


@pytest.fixture
def varied_rewards(monkeypatch):
    """O modelo aleatório pode não gerar nenhuma expressão com R² > 0 (depende da versão do
    torch). Inválidas recebem uma recompensa determinística por texto para haver sinal.

    Desde c71de32 as inválidas de parse/variáveis/nan nascem em ``reward._eval_pure`` (função
    de módulo) e só "unterminated" passa por ``Evaluator._invalid``: os dois precisam do patch.
    Com só o segundo, o canário quebrava no CI (torch 2.5.1 não gera nenhuma válida)."""
    import dataclasses
    import zlib
    from seriguela import reward

    def varied(ev, text):
        return dataclasses.replace(ev, reward=(zlib.crc32(text.encode()) % 100) / 1000.0)

    original_invalid = reward.Evaluator._invalid
    monkeypatch.setattr(reward.Evaluator, "_invalid",
                        lambda self, text, error: varied(original_invalid(self, text, error), text))
    original_pure = reward._eval_pure

    def pure(text, *args, **kwargs):
        ev = original_pure(text, *args, **kwargs)
        return ev if ev.valid else varied(ev, text)
    monkeypatch.setattr(reward, "_eval_pure", pure)


@pytest.mark.parametrize("algo,replay", canary.ARMS)
def test_canary_passes_on_every_arm(problem, varied_rewards, algo, replay):
    ok, detail = canary.check_arm(algo, replay, args(), make_policy, problem)
    assert ok, detail


def test_canary_fails_when_a_tripwire_fires(problem, monkeypatch):
    from seriguela import trainer
    monkeypatch.setattr(trainer, "evaluators_agree", lambda *a, **k: False)
    ok, detail = canary.check_arm("bon", "none", args(), make_policy, problem)
    assert not ok and "tripwire" in detail


def test_canary_fails_when_learning_arm_never_sees_signal(problem, monkeypatch):
    from seriguela import trainer
    monkeypatch.setattr(trainer.advantages, "compute",
                        lambda kind, r, eps: (np.zeros(len(r)), np.ones(len(r), bool)))
    ok, detail = canary.check_arm("ppo", "none", args(), make_policy, problem)
    assert not ok and "recompensas distintas" in detail
