"""Recompensa: de uma expressão (texto) para um ``Eval`` com R² e recompensa.

A recompensa é uma função monótona do ajuste no TREINO, sem degraus:

* ``r2``    -> ``clip(R², 0, 1)``
* ``nrmse`` -> ``1 / (1 + NRMSE)`` (a do DSR; dá sinal mesmo com R² < 0)

Expressões inválidas recebem ``invalid_reward`` e ENTRAM na atualização da política
(na v2 eram filtradas antes da loss; e R² em [0, 0.5) valia 0, uma zona morta).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .data import Problem
from .expr import Expression, InvalidExpression, complexity, r2_score


_WORKER_STATE: Dict = {}


def _init_eval_worker(x_train: np.ndarray, y_train: np.ndarray, y_std: float, n_vars: int,
                      reward: str, const_mode: str, invalid_reward: float, is_prefix: bool) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        x_train=x_train, y_train=y_train, y_std=y_std, n_vars=n_vars,
        reward=reward, const_mode=const_mode, invalid_reward=invalid_reward, is_prefix=is_prefix,
    )


def _eval_pure(text: str, x_train: np.ndarray, y_train: np.ndarray, y_std: float, n_vars: int,
               reward: str, const_mode: str, invalid_reward: float, is_prefix: bool) -> Eval:
    try:
        expr = Expression(text, is_prefix)
    except InvalidExpression:
        return Eval(text, False, float("-inf"), invalid_reward, complexity(text, is_prefix), "parse")
    if expr.max_var > n_vars:
        return Eval(text, False, float("-inf"), invalid_reward, complexity(text, is_prefix), "variables")
    constants = expr.fit_constants(x_train, y_train) if const_mode == "fit" else np.ones(expr.n_const)
    pred = expr.evaluate(x_train, constants)
    if not np.all(np.isfinite(pred)):
        return Eval(text, False, float("-inf"), invalid_reward, complexity(text, is_prefix), "nan")
    r2 = r2_score(y_train, pred)
    if reward == "r2":
        value = float(np.clip(r2, 0.0, 1.0))
    else:
        value = float(1.0 / (1.0 + np.sqrt(np.mean((y_train - pred) ** 2)) / y_std))
    return Eval(text, True, r2, value, complexity(text, is_prefix), "",
                tuple(float(c) for c in constants))


def _eval_worker_fn(text: str) -> Eval:
    s = _WORKER_STATE
    return _eval_pure(text, s["x_train"], s["y_train"], s["y_std"], s["n_vars"],
                      s["reward"], s["const_mode"], s["invalid_reward"], s["is_prefix"])


@dataclass(frozen=True)
class Eval:
    expression: str
    valid: bool
    r2: float            # no treino; -inf se inválida
    reward: float
    complexity: int
    error: str = ""      # "", "parse", "variables", "nan", "unterminated"
    constants: tuple = ()


class Evaluator:
    """Avalia expressões sobre o treino de um problema, com cache por texto."""

    def __init__(self, problem: Problem, reward: str = "r2", const_mode: str = "one",
                 invalid_reward: float = 0.0, is_prefix: bool = False, eval_workers: int = 1):
        if reward not in ("r2", "nrmse"):
            raise ValueError(f"recompensa desconhecida: {reward}")
        if const_mode not in ("one", "fit"):
            raise ValueError(f"const_mode desconhecido: {const_mode}")
        self.problem = problem
        self.reward = reward
        self.const_mode = const_mode
        self.invalid_reward = invalid_reward
        self.is_prefix = is_prefix
        self.eval_workers = max(1, int(eval_workers))
        self._y_std = float(np.std(problem.y_train)) or 1.0
        self._cache: Dict[str, Eval] = {}
        self._pool: Optional[ProcessPoolExecutor] = None
        self.calls = 0          # pedidos (com repetição)
        self.unique = 0         # avaliações de fato executadas

    def _invalid(self, text: str, error: str) -> Eval:
        return Eval(text, False, float("-inf"), self.invalid_reward,
                    complexity(text, self.is_prefix), error)

    def _evaluate(self, text: str) -> Eval:
        return _eval_pure(text, self.problem.x_train, self.problem.y_train, self._y_std,
                          self.problem.n_vars, self.reward, self.const_mode,
                          self.invalid_reward, self.is_prefix)

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(
                max_workers=self.eval_workers,
                mp_context=ctx,
                initializer=_init_eval_worker,
                initargs=(
                    self.problem.x_train, self.problem.y_train, self._y_std,
                    self.problem.n_vars, self.reward, self.const_mode,
                    self.invalid_reward, self.is_prefix,
                ),
            )
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def evaluate_batch(self, texts: Sequence[Optional[str]]) -> List[Eval]:
        """Avalia um lote inteiro (paralelizando ``const_mode='fit'`` nos vCPUs disponíveis)."""
        if self.eval_workers > 1 and self.const_mode == "fit":
            todo = list(dict.fromkeys(t for t in texts if t is not None and t not in self._cache))
            if len(todo) >= 16:
                pool = self._get_pool()
                chunk = max(1, len(todo) // (self.eval_workers * 4))
                for text, ev in zip(todo, pool.map(_eval_worker_fn, todo, chunksize=chunk)):
                    self._cache[text] = ev
                    self.unique += 1
        return [self(t) for t in texts]

    def __call__(self, text: Optional[str]) -> Eval:
        self.calls += 1
        if text is None:
            return self._invalid("", "unterminated")
        cached = self._cache.get(text)
        if cached is None:
            cached = self._evaluate(text)
            self._cache[text] = cached
            self.unique += 1
        return cached

    def test_r2(self, ev: Eval) -> Optional[float]:
        """R² no TESTE com as constantes escolhidas no treino. Chamado uma vez, no fim."""
        if not ev.valid:
            return None
        pred = Expression(ev.expression, self.is_prefix).evaluate(self.problem.x_test, ev.constants)
        value = r2_score(self.problem.y_test, pred)
        return value if np.isfinite(value) else None
