"""Prova de equivalência das otimizações feitas no meio do G3 contra o protocolo congelado (89b7d65).

* ``c71de32``: avaliação com L-BFGS-B paralelo (``Evaluator.evaluate_batch``) tem de ser BIT A BIT igual
  ao avaliador congelado, chamado texto a texto como fazia o trainer em 89b7d65.
* ``09d0f6f``: ordenar os minibatches por comprimento em ``trainer._update`` é MATEMATICAMENTE idêntico.
  O gradiente é acumulado em todos os minibatches e há um ``optimizer.step()`` por época, então só muda a
  ordem das somas em ponto flutuante. Os pesos após o update coincidem até o arredondamento de float32.

Roda em CPU, sem download, com o modelo minúsculo do conftest.
"""
import types
from typing import Dict, Optional

import numpy as np
import pytest
import torch

from conftest import make_policy
from seriguela import trainer
from seriguela.data import load_problem
from seriguela.expr import Expression, InvalidExpression, complexity, r2_score
from seriguela.reward import Eval, Evaluator


class FrozenEvaluator89b7d65:
    """Cópia literal de ``seriguela.reward.Evaluator`` em 89b7d65 (protocolo congelado do G3)."""

    def __init__(self, problem, reward="r2", const_mode="one", invalid_reward=0.0, is_prefix=False):
        self.problem = problem
        self.reward = reward
        self.const_mode = const_mode
        self.invalid_reward = invalid_reward
        self.is_prefix = is_prefix
        self._y_std = float(np.std(problem.y_train)) or 1.0
        self._cache: Dict[str, Eval] = {}
        self.calls = 0
        self.unique = 0

    def _invalid(self, text, error):
        return Eval(text, False, float("-inf"), self.invalid_reward, complexity(text, self.is_prefix), error)

    def _evaluate(self, text):
        try:
            expr = Expression(text, self.is_prefix)
        except InvalidExpression:
            return self._invalid(text, "parse")
        if expr.max_var > self.problem.n_vars:
            return self._invalid(text, "variables")
        X, y = self.problem.x_train, self.problem.y_train
        constants = expr.fit_constants(X, y) if self.const_mode == "fit" else np.ones(expr.n_const)
        pred = expr.evaluate(X, constants)
        if not np.all(np.isfinite(pred)):
            return self._invalid(text, "nan")
        r2 = r2_score(y, pred)
        if self.reward == "r2":
            value = float(np.clip(r2, 0.0, 1.0))
        else:
            value = float(1.0 / (1.0 + np.sqrt(np.mean((y - pred) ** 2)) / self._y_std))
        return Eval(text, True, r2, value, complexity(text, self.is_prefix), "",
                    tuple(float(c) for c in constants))

    def __call__(self, text: Optional[str]):
        self.calls += 1
        if text is None:
            return self._invalid("", "unterminated")
        cached = self._cache.get(text)
        if cached is None:
            cached = self._evaluate(text)
            self._cache[text] = cached
            self.unique += 1
        return cached


def corpus():
    valid = [f"C*sin(x_1**2)*cos(x_1) + C*{i}*x_1" if i % 3 == 0 else f"C*cos(C*x_1) + C*x_1**2 - {i}"
             for i in range(40)]
    valid += ["x_1", "C", "C*x_1 + C", "sin(x_1) + sin(x_1**2)", "C*x_1**C", "exp(C*x_1)", "x_1/(x_1 - x_1)"]
    broken = ["sin(", "x_1 +", ")", "x_2 + 1", "x_9*C", "", None]
    return valid + broken + valid[:12] + [None, "sin("]     # duplicatas exercitam o cache


@pytest.mark.parametrize("reward", ["r2", "nrmse"])
@pytest.mark.parametrize("const_mode,workers", [("one", 1), ("fit", 1), ("fit", 4)])
def test_c71de32_evaluation_is_bit_identical_to_frozen_protocol(reward, const_mode, workers):
    problem = load_problem("nguyen_5", seed=42)
    texts = corpus()
    frozen = FrozenEvaluator89b7d65(problem, reward, const_mode)
    expected = [frozen(t) for t in texts]                      # como o trainer de 89b7d65 chamava
    current = Evaluator(problem, reward, const_mode, eval_workers=workers)
    try:
        got = current.evaluate_batch(texts)                    # como o trainer chama desde c71de32
    finally:
        current.close()
    assert got == expected                                     # Eval é frozen dataclass: igualdade exata
    assert (current.calls, current.unique) == (frozen.calls, frozen.unique)
    assert any(e.valid for e in expected) and any(not e.valid for e in expected)


class _NumpyWithoutSort(types.ModuleType):
    """``numpy`` com ``argsort`` neutro: reproduz o ``_update`` de antes de 09d0f6f."""

    def __init__(self):
        super().__init__("numpy_without_sort")

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def argsort(a, kind=None):
        return np.arange(len(a))


def _run_update(monkeypatch, algo, replay, update_mb, sort, seqs, rewards, n_fresh):
    policy = make_policy(seed=0)
    cfg = trainer.RunConfig(problem="toy", algo=algo, replay=replay, steps=1, batch=len(seqs),
                            update_mb=update_mb, seed=0).resolved()
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=1e-2, weight_decay=0.0)
    with monkeypatch.context() as m:
        if not sort:
            m.setattr(trainer, "np", _NumpyWithoutSort())
        stats = trainer._update(policy, optimizer, cfg, seqs, rewards, n_fresh, temp=1.0)
    return stats, [p.detach().clone() for p in policy.trainable_parameters()]


@pytest.mark.parametrize("algo,replay", [("ppo", "none"), ("ppo", "elite"), ("rspg", "none"), ("rspg", "elite")])
def test_09d0f6f_length_sorted_minibatches_are_mathematically_identical(monkeypatch, algo, replay):
    rng = np.random.default_rng(7)
    vocab = 16
    seqs = [list(rng.integers(1, vocab, size=int(n))) + [0] for n in rng.integers(2, 30, size=24)]
    rewards = list(rng.uniform(0.0, 1.0, size=len(seqs)))
    n_fresh = 16 if replay == "elite" else len(seqs)
    initial = [p.detach().clone() for p in make_policy(seed=0).trainable_parameters()]

    s_sorted, w_sorted = _run_update(monkeypatch, algo, replay, 4, True, seqs, rewards, n_fresh)
    s_plain, w_plain = _run_update(monkeypatch, algo, replay, 4, False, seqs, rewards, n_fresh)
    s_single, w_single = _run_update(monkeypatch, algo, replay, len(seqs), True, seqs, rewards, n_fresh)

    assert s_sorted["updated"] and s_sorted["epochs_used"] == s_plain["epochs_used"] == s_single["epochs_used"]
    assert any(not torch.equal(a, b) for a, b in zip(w_sorted, initial)), "o update não mexeu nos pesos"
    for a, b, c in zip(w_sorted, w_plain, w_single):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)    # 09d0f6f × comportamento anterior
        torch.testing.assert_close(a, c, rtol=1e-5, atol=1e-6)    # × um único minibatch (sem ordenação)
    assert s_sorted["loss"] == pytest.approx(s_plain["loss"], rel=1e-5, abs=1e-7)
    assert s_sorted["approx_kl"] == pytest.approx(s_plain["approx_kl"], rel=1e-4, abs=1e-8)
