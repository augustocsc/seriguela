"""Testes de equivalência bit a bit e speedup da avaliação L-BFGS-B paralela."""
import time

from seriguela.data import load_problem
from seriguela.reward import Evaluator


def test_parallel_evaluate_batch_matches_sequential_bit_for_bit():
    prob = load_problem("nguyen_5", seed=42)
    exprs = [
        f"C*sin(x_1**2)*cos(x_1) + C*{i}*x_1" if i % 3 == 0 else f"C*cos(C*x_1) + C*x_1**2 - {i}"
        for i in range(120)
    ]
    # Inclui duplicatas, None e inválidas para validar cache + contadores
    exprs = exprs + exprs[:10] + [None, "sin(", "x_9 + 1"]

    ev1 = Evaluator(prob, reward="nrmse", const_mode="fit", eval_workers=1)
    t0 = time.time()
    r1 = ev1.evaluate_batch(exprs)
    dt1 = time.time() - t0

    evp = Evaluator(prob, reward="nrmse", const_mode="fit", eval_workers=4)
    try:
        evp._get_pool()  # warmup (pago 1 vez por run)
        t0 = time.time()
        rp = evp.evaluate_batch(exprs)
        dtp = time.time() - t0
    finally:
        evp.close()

    assert r1 == rp
    assert ev1.calls == evp.calls
    assert ev1.unique == evp.unique
    print(f"\n[bench] 1-worker={dt1:.2f}s vs 4-workers={dtp:.2f}s (speedup={dt1 / max(dtp, 1e-6):.2f}x)")
