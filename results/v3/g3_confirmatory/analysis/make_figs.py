"""Figuras e tabelas finais do G3 confirmatório (lê results/v3/g3_confirmatory)."""
import json, glob, sys, collections
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from seriguela import collect, analysis

ROOT = Path("results/v3/g3_confirmatory")
OUT = ROOT / "analysis"
FIG = OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
ARMS = ["bon", "ppo", "ppo+elite", "ppo+random", "rspg", "rspg+elite", "rspg+random"]
COLORS = {"bon": "#6b6b6b", "ppo": "#1f5fa8", "ppo+elite": "#0b3d75", "ppo+random": "#7fa8d6",
          "rspg": "#b5541c", "rspg+elite": "#7a3410", "rspg+random": "#e0a37a"}

frame = collect.load(ROOT, allow_mixed=True)
frame["exact"] = (frame["solved_symbolic"] == True).astype(float)  # noqa: E712
frame["acc"] = frame["solved_accuracy"].astype(float)

# ---- metadados por run (hardware, relógio)
meta = []
for f in glob.glob(str(ROOT / "**/seed_*.json"), recursive=True):
    j = json.load(open(f))
    p = j["provenance"]
    arm = Path(f).parent.name
    gpu = str(p.get("gpu") or "")
    hw = "A100" if "A100" in gpu else "L4" if "L4" in gpu else "T4" if "T4" in gpu else (gpu or "?")
    try:
        secs = (datetime.fromisoformat(p["finished"]) - datetime.fromisoformat(p["started"])).total_seconds()
    except Exception:
        secs = np.nan
    meta.append(dict(problem=j["problem"], arm=arm, seed=j["seed"], hw=hw, secs=secs))
meta = pd.DataFrame(meta)

# ---- 1. taxa por braço com IC bootstrap sobre problemas
def per_problem_rate(col):
    return frame.groupby(["arm", "problem"])[col].mean().unstack("arm")[ARMS]

rng = np.random.default_rng(0)
rows = []
for col, lab in [("exact", "Recuperação simbólica exata"), ("acc", "R² de teste ≥ 0,99")]:
    pp = per_problem_rate(col)
    idx = rng.integers(0, len(pp), size=(10000, len(pp)))
    for a in ARMS:
        v = pp[a].to_numpy()
        boots = v[idx].mean(axis=1)
        rows.append(dict(metric=lab, arm=a, rate=v.mean(), lo=np.quantile(boots, .025), hi=np.quantile(boots, .975)))
rates = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, (lab, g) in zip(axes, rates.groupby("metric", sort=False)):
    g = g.set_index("arm").loc[ARMS]
    ax.bar(range(len(ARMS)), g["rate"] * 100, color=[COLORS[a] for a in ARMS])
    ax.errorbar(range(len(ARMS)), g["rate"] * 100, yerr=[(g["rate"] - g["lo"]) * 100, (g["hi"] - g["rate"]) * 100],
                fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(range(len(ARMS)), ARMS, rotation=30, ha="right")
    ax.set_ylabel("% dos runs")
    ax.set_title(lab)
    ax.grid(axis="y", alpha=.3)
fig.suptitle("G3 confirmatório: 20 problemas × 5 seeds por braço (IC 95% por bootstrap de problemas)")
fig.tight_layout()
fig.savefig(FIG / "taxa_por_braco.png", dpi=160)
plt.close(fig)

# ---- 2. mapa de calor por problema (exatos de 5)
pp = frame.groupby(["problem", "arm"])["exact"].sum().unstack("arm")[ARMS]
pp = pp.loc[pp.sum(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(pp.to_numpy(), cmap="Blues", vmin=0, vmax=5, aspect="auto")
for i in range(pp.shape[0]):
    for k in range(pp.shape[1]):
        v = int(pp.iat[i, k])
        ax.text(k, i, v, ha="center", va="center", color="white" if v >= 3 else "black", fontsize=8)
ax.set_xticks(range(len(ARMS)), ARMS, rotation=30, ha="right")
ax.set_yticks(range(len(pp)), pp.index, fontsize=8)
ax.set_title("Recuperações exatas por problema (de 5 seeds)")
fig.colorbar(im, ax=ax, shrink=.6)
fig.tight_layout()
fig.savefig(FIG / "exatos_por_problema.png", dpi=160)
plt.close(fig)

# ---- 3. forest plot dos contrastes pré-registrados
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, metric, lab in [(axes[0], "solved_symbolic", "Recuperação exata"), (axes[1], "solved_accuracy", "R² ≥ 0,99")]:
    cs = json.load(open(OUT / f"contrasts_{metric}.json"))["contrasts"]
    names = [c["name"] for c in cs]
    for i, c in enumerate(cs):
        ax.plot([c["ci_low"] * 100, c["ci_high"] * 100], [i, i], color="black", lw=1.5)
        ax.plot(c["estimate"] * 100, i, "o", color="#0b3d75")
        ax.text(max(c["ci_high"] * 100, 0) + 1.5, i, f"p_Holm={c['p_holm']:.2f}", va="center", fontsize=8)
    ax.axvline(0, color="gray", ls="--", lw=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("Δ em pontos percentuais (média por problema)")
    ax.set_title(lab)
    ax.grid(axis="x", alpha=.3)
fig.suptitle("Contrastes pré-registrados (IC 95% bootstrap; Holm sobre 6 hipóteses)")
fig.tight_layout()
fig.savefig(FIG / "contrastes.png", dpi=160)
plt.close(fig)

# ---- 4. hardware e relógio por braço
hw = pd.crosstab(meta["arm"], meta["hw"], normalize="index").loc[ARMS] * 100
clock = meta.groupby("arm")["secs"].median().loc[ARMS]

# ---- 5. poder: quantos problemas para detectar o efeito observado
power_rows = []
for name, w in [("H3_vs_bon", {"ppo+elite": 1, "bon": -1}), ("H4_ppo_mechanism", {"ppo+elite": 1, "ppo+random": -1}),
                ("H1_ppo", {"ppo+elite": 1, "ppo": -1})]:
    d, _ = analysis._problem_contrast_vector(frame, w, "solved_symbolic")
    delta = abs(d.mean())
    power_rows.append(dict(contrast=name, delta=delta, sd=d.std(ddof=1),
                           n_alpha05=analysis.required_problems(d, delta, alpha=0.05),
                           n_holm=analysis.required_problems(d, delta, alpha=0.05 / 6),
                           informative=int((d != 0).sum())))
power = pd.DataFrame(power_rows)

pd.set_option("display.width", 200)
with open(OUT / "tabelas.md", "w", encoding="utf-8") as fh:
    fh.write("## Taxas por braço (média por problema, IC 95% bootstrap)\n\n")
    t = rates.copy()
    for c in ("rate", "lo", "hi"):
        t[c] = (t[c] * 100).round(1)
    fh.write(t.to_markdown(index=False) + "\n\n")
    fh.write("## Hardware por braço (% dos runs)\n\n" + hw.round(0).to_markdown() + "\n\n")
    fh.write("## Tempo de relógio mediano por run (s)\n\n" + clock.round(0).to_frame("segundos").to_markdown() + "\n\n")
    fh.write("## Poder: problemas necessários para o efeito observado (80%)\n\n" + power.round(3).to_markdown(index=False) + "\n")
print(open(OUT / "tabelas.md", encoding="utf-8").read())
