"""Completude cega de uma campanha: quantos problemas têm TODAS as células (braço × seed) prontas.

Só testa a EXISTÊNCIA de ``<out>/<problema>/<braço>/seed_<n>.json``. Nunca abre esses arquivos nem
lê métrica nenhuma, para poder rodar no meio de um confirmatório sem abrir margem para
*optional stopping*. A análise pré-registrada usa apenas problemas completos (células pareadas),
então o que importa operacionalmente é fechar problemas inteiros, em ordem.

Uso::

    python scripts/g3_completeness.py                       # campaigns/g3_confirmatory.json
    python scripts/g3_completeness.py --next 5              # CU para fechar os 5 próximos incompletos
    python scripts/g3_completeness.py --cost ppo+elite=1.2  # sobrescreve custo/run de um braço
    python scripts/g3_completeness.py --json out.json

Os custos por run (CU) são estimativas medidas na L4 com ``--parallel 2``: ``bon`` e ``ppo`` vêm de
blocos do G3, os demais do G2 (``PROGRESSO_V3.md``). São anteriores ao L-BFGS-B paralelo (``c71de32``)
e à ordenação por comprimento (``09d0f6f``), então tendem a superestimar. Use ``--cost`` para
atualizar.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
SEED_FILE = re.compile(r"^seed_(\d+)\.json$")
FAILED_FILE = re.compile(r"^seed_(\d+)\.failed\.json$")

DEFAULT_COST_CU = {
    "bon": 0.58, "ppo": 1.33, "ppo+elite": 1.85, "ppo+random": 1.85,
    "rspg": 0.44, "rspg+elite": 0.52, "rspg+random": 0.52,
}


def arm_name(algo: str, replay: str) -> str:
    return algo if replay == "none" else f"{algo}+{replay}"


def expected_cells(spec: Dict) -> Dict[str, Dict[str, List[int]]]:
    """``{problema: {braço: [seeds]}}`` na ordem em que os problemas aparecem na campanha."""
    cells: Dict[str, Dict[str, List[int]]] = {}
    for cell in spec["cells"]:
        for problem in cell["problems"]:
            arms = cells.setdefault(problem, {})
            for algo in cell["algos"]:
                for replay in cell.get("replays", ["none"]):
                    seeds = arms.setdefault(arm_name(algo, replay), [])
                    seeds.extend(s for s in cell["seeds"] if s not in seeds)
    return cells


def scan(spec: Dict, root: Path = REPO, costs: Optional[Dict[str, float]] = None) -> Dict:
    """Conta arquivos (sem abri-los) e devolve o resumo da campanha."""
    costs = {**DEFAULT_COST_CU, **(costs or {})}
    out = root / spec["out"]
    rows, failed, unknown_cost = [], [], set()
    for problem, arms in expected_cells(spec).items():
        done: Dict[str, int] = {}
        missing: Dict[str, List[int]] = {}
        for arm, seeds in arms.items():
            folder = out / problem / arm
            present = set()
            if folder.is_dir():
                for f in folder.iterdir():
                    m = SEED_FILE.match(f.name)
                    if m:
                        present.add(int(m.group(1)))
                    elif FAILED_FILE.match(f.name):
                        failed.append(str(f.relative_to(root)))
            done[arm] = len(present & set(seeds))
            lacking = [s for s in seeds if s not in present]
            if lacking:
                missing[arm] = lacking
        cu = 0.0
        for arm, lacking in missing.items():
            if arm not in costs:
                unknown_cost.add(arm)
            cu += len(lacking) * costs.get(arm, 0.0)
        total = sum(len(s) for s in arms.values())
        rows.append({"problem": problem, "done": sum(done.values()), "total": total,
                     "complete": not missing, "per_arm": done,
                     "missing": missing, "cu_to_close": round(cu, 2)})
    complete = [r["problem"] for r in rows if r["complete"]]
    return {
        "campaign": spec.get("name"), "out": spec["out"],
        "runs_done": sum(r["done"] for r in rows), "runs_total": sum(r["total"] for r in rows),
        "problems_complete": len(complete), "problems_total": len(rows), "complete": complete,
        "cu_to_close_all": round(sum(r["cu_to_close"] for r in rows), 2),
        "failed_files": failed, "arms_without_cost": sorted(unknown_cost),
        "costs_cu_per_run": costs, "problems": rows,
    }


def report(summary: Dict, next_k: int = 5) -> str:
    arms = list(summary["problems"][0]["per_arm"]) if summary["problems"] else []
    width = max([len(r["problem"]) for r in summary["problems"]] + [8])
    lines = [f"{summary['campaign']}: {summary['runs_done']}/{summary['runs_total']} runs · "
             f"{summary['problems_complete']}/{summary['problems_total']} problemas completos",
             "", f"{'problema':<{width}}  ok  " + " ".join(f"{a:>11}" for a in arms) + "   CU p/ fechar"]
    for r in summary["problems"]:
        cols = " ".join(f"{r['per_arm'][a]:>11}" for a in arms)
        lines.append(f"{r['problem']:<{width}}  {'✓ ' if r['complete'] else '  '}  {cols}   {r['cu_to_close']:>8.2f}")
    pending = [r for r in summary["problems"] if not r["complete"]]
    lines += ["", f"Próximos {min(next_k, len(pending))} incompletos, na ordem da campanha (CU acumulado):"]
    acc = 0.0
    for r in pending[:next_k]:
        acc += r["cu_to_close"]
        lines.append(f"  {r['problem']:<{width}} faltam {r['total'] - r['done']:>2} runs · "
                     f"{r['cu_to_close']:6.2f} CU · acumulado {acc:7.2f} CU")
    lines.append(f"\nCU estimado para fechar tudo: {summary['cu_to_close_all']:.2f}")
    if summary["arms_without_cost"]:
        lines.append(f"AVISO: braços sem custo conhecido (contados como 0 CU): {summary['arms_without_cost']}")
    if summary["failed_files"]:
        lines.append(f"AVISO: {len(summary['failed_files'])} arquivo(s) .failed.json: "
                     + ", ".join(summary["failed_files"]))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign", nargs="?", default="campaigns/g3_confirmatory.json")
    parser.add_argument("--root", default=str(REPO), help="raiz do repositório (onde está results/)")
    parser.add_argument("--next", type=int, default=5, dest="next_k")
    parser.add_argument("--cost", action="append", default=[], metavar="BRAÇO=CU",
                        help="sobrescreve o custo estimado por run de um braço")
    parser.add_argument("--json", help="grava o resumo completo em JSON")
    args = parser.parse_args(argv)
    costs = {}
    for item in args.cost:
        arm, _, value = item.partition("=")
        costs[arm.strip()] = float(value)
    root = Path(args.root)
    campaign = Path(args.campaign)
    spec = json.loads((campaign if campaign.is_absolute() else root / campaign).read_text(encoding="utf-8"))
    summary = scan(spec, root, costs)
    print(report(summary, args.next_k))
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
