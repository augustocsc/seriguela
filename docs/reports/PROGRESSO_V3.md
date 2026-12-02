# Log de Progresso — Seriguela v3

> Registro vivo das execuções, decisões experimentais, consumo de Compute Units (Colab) e próximos passos no branch `claude/parecer-academico-analise-d028ed`.
> Plano mestre: [PLANO_V3_2026-11.md](PLANO_V3_2026-11.md) | Auditoria SFT/Dados: [SFT_AND_DATASET_AUDIT_2026-11.md](SFT_AND_DATASET_AUDIT_2026-11.md) | Relatório G2: [G2_DEV_PANEL_REPORT.md](G2_DEV_PANEL_REPORT.md)

---

## 1. Linha do tempo e orçamento (Colab CUs)

Saldo inicial: **`600.00 CU`** (L4 medida a **`2.33 CU/h`**).

| Data | Etapa | Commit | Status | Custo (CU) | Saldo final (CU) | Observações |
|---|---|---|---|---|---|---|
| 2026-11-25/26 | Correções v3 + auditoria SFT/dados + G1 timing L4 | `db9ecbb`–`4d4cdd6` | Concluído | `4.10` | `595.90` | 132/132 testes locais + G0/G1 na L4; `update_mb=32`, `srbench_truth` (121 Feynman + 14 Strogatz), `OPERATORS` alinhado ao SFT |
| 2026-11-27 | `g2a_r2` (parte 1: 4/12 antes de queda de websocket) | `4d4cdd6` | Interrompido | `4.77` | `591.13` | Motivou refatoração de `seriguela/colab.py` |
| 2026-11-27 | `g2a_r2` (execução desacoplada 8/12 + retomada 12/12) | `d73c6e2` → `0ce25ca` | **12/12 concluído** | `16.61` | `574.52` | Zero falhas de tripwire; sync incremental funcionou em todas as quedas de websocket |
| 2026-11-27 | `g2a_nrmse` (12/12 numa sessão) | `0ce25ca` | **12/12 concluído** | `11.76` | `562.76` | 5,08h de L4, 0 falhas |
| 2026-11-27 | `g2b_lr3e5` (`lr=3e-5`, `nrmse`, 8 runs) | `c947922` | **8/8 concluído** | `9.63` | `552.94` | 4,14h de L4, 0 falhas (`Active assignments: 0`) |
| 2026-11-27/28 | `g2_dev_panel` (bloco 1: 12 reaproveitados + 26 novos) | `0ee8f66` | 38/60 salvos | `23.41` | `529.33` | 10,05h de L4, 0 falhas |
| 2026-11-28 | `g2_dev_panel` (bloco 2: 22 finais) | `3e4e5a9` | **60/60 concluído** | `21.16` | **`508.17`** | 9,08h de L4, 0 falhas, 0 colapsos (`Active assignments: 0`) |
| 2026-11-28/29 | `g3_confirmatory` (bloco 1: 40 `bon` com `--const_mode fit`, `--parallel 2`) | `89b7d65` | 40/700 salvos | `23.68` | `484.49` | 10,05h de L4, 0 falhas (`0,584 CU/run`) |
| 2026-11-29 | `g3_confirmatory` (bloco 2: +27 `bon` com `--parallel 3`) | `4797a7d` | 67/700 salvos | `19.50` | `464.93` | 8,33h de L4, 0 falhas (`--parallel 2` confirmado ótimo) |
| 2026-11-29 | **Migração para GitHub Actions Autônomo** | `main` + `v3` | **Ativo na nuvem** | blocos de `12.5 CU` (~5,1h) | — | Workflow `.github/workflows/colab_campaign.yml` (cron `7 */2 * * *` + `concurrency` sequencial + `git push` incremental a cada 8 runs para este branch!). Veja como checar abaixo e em [HANDOFF_MAQUINA_REMOTA.md](HANDOFF_MAQUINA_REMOTA.md). |
| 2026-11-29 | Incidente infra no 1º bloco via Actions: `DirtyTreeError` | `9580b13` → fix neste branch | 67/700 (2 runs abortaram antes de treinar) | `0.07` | `464.86` | Desde `05480d5` os resultados são versionados e a campanha reescreve `campaign_status.json` (rastreado) → `provenance.git_state` acusava árvore suja. Fix: `results/` e `outputs/` fora do critério de sujeira + `tests/test_provenance.py`; `.failed.json` apagados conforme instrução do `campaign.work`. Código congelado do G3 intocado. Os 503 da L4 de manhã eram falta de GPU (diagnóstico em 21:34 UTC criou L4/T4/CPU via Actions); o `schedule` do workflow não disparou nenhuma vez — blocos estão sendo disparados manualmente. |
| 2026-11-30 / 12-01 | `g3_confirmatory` — `bon` 100/100 + RL inicial + L-BFGS-B paralelo + Multi-GPU (L4 + T4) | `c71de32` → `8a6384d` | 226/700 salvos | `~109` | `356.02` (Conta 1) | `bon` fechado `100/100`; 2/20 problemas completos nos 7 braços (`II_11_27`, `II_13_34`). Regra de parada fixa registrada: fechar **20/20 problemas (`700/700` runs)** sem inspeção/comparação de métricas por braço até o término (*blinding* contra *optional stopping*). Otimizações durante G3: `c71de32` (L-BFGS-B paralelo, **bit-a-bit idêntico** ao avaliador congelado de `89b7d65`) e `09d0f6f` (ordenação por comprimento nos minibatches do PPO, **matematicamente idêntico**, diferindo apenas na ordem de soma FP32 `≤ 2,4·10⁻⁷`); prova formal em `tests/test_frozen_equivalence.py`. |
| 2026-12-01 / 02 | 2ª conta Colab (`+355,27 CU`) + especialização `ppo*` (L4/A100) vs `rspg*` (T4) + sync blindado + *length-bucketing* no PPO | `383eb18` → `836265b` | **248/700 salvos** (`273+` ao vivo) | `~29` (C1) + `~10` (C2) | `327.28` (C1) + `~345` (C2) | Shards disjuntos (`g3_ppo_acct1`, `g3_ppo_acct2`, `g3_rspg_t4`, `g3_rspg_acct2`), `campaign_status.json` fora do Git + `upload-artifact` de segurança, ordenação por comprimento nos minibatches do `_update()` (`-58,8%` padding em `lm_head`/`log_softmax`, matematicamente idêntico). |

---

## 2. Portões e decisões registradas

### Infraestrutura e Análise Pré-Registrada
- `seriguela/colab.py`: execução desacoplada (`start_new_session=True`), *polling* curto a cada 45s (absorve quedas de websocket), download incremental e retomada automática (`colab upload` de `seed_*.json`).
- `seriguela/analysis.py`: contrastes H1–H5 com Holm-Bonferroni, bootstrap por cluster, Mantel-Haenszel, teto de expressividade e **seleção offline por BIC pré-registrada** (`commit 6ab9e87`, `0 CU`).
- Suite offline atual: **137/137 testes `pytest` passando**.

### G2-A — Comparação `reward=r2` vs `reward=nrmse` (24/24 runs válidos)
- **Decisão 6 fechada:** **`nrmse` adotado**. `r2` zerava 99,6%–100% do batch em `nguyen_5`; `nrmse` reduziu `zero_reward_frac` para `12,8%` e elevou `mean_reward` em `+21%` a `+42%` sobre `bon`.

### G2-B — Calibração de `lr=3e-5` com `nrmse` (8/8 runs válidos)
- `lr=5e-6` praticamente congelava a política (`kl ≈ 0.003–0.036`, `0/8` matches simbólicos).
- **`lr=3e-5`** desbloqueou a descoberta simbólica (`4/8` matches exatos: `3/4` `ppo+elite`, `1/4` `rspg+elite`, vs `0/4` `bon`).

### G2 Completo — Painel de Desenvolvimento Nguyen ([g2_dev_panel.json](../../campaigns/g2_dev_panel.json), **60/60 válidos, 0 colapsos**)

6 problemas (`nguyen_1, 4, 5, 7, 9, 10`) × 5 braços × 2 seeds (`42, 123`), `steps=100`, `batch=1024`, `reward=nrmse`, `lr=3e-5`, `const_mode=one`. Relatório completo em [G2_DEV_PANEL_REPORT.md](G2_DEV_PANEL_REPORT.md).

| Braço | Runs | Match simbólico | Taxa | Mediana `test_r2` | Mediana `kl_from_prior` | Tempo médio (L4) | Custo médio (`parallel=2`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bon` | 12 | 2/12 | 16.7% | 0.9883 | `0.000` | 22.9 min | ~0.44 CU |
| `ppo` (sem replay) | 12 | 0/12 | **0.0%** | 0.9886 | **`1.471`** | 68.3 min | ~1.33 CU |
| **`ppo+elite`** | 12 | **5/12** | **41.7%** | **0.9985** | **`0.782`** | 95.5 min | ~1.85 CU |
| `rspg` (sem replay) | 12 | 3/12 | 25.0% | 0.9927 | `0.152` | 22.7 min | ~0.44 CU |
| `rspg+elite` | 12 | 3/12 | 25.0% | 0.9928 | `0.163` | 26.7 min | ~0.52 CU |

**Achados-chave do G2 (já alinham exatamente com H1, H2 e H3):**
1. **H1 dentro do PPO (`ppo+elite` vs `ppo`):** `+41.7 pp` (`5/12` vs `0/12`, Mantel-Haenszel `OR = 11.00`, IC 95% bootstrap `[+0.083, +0.750]`). Sem replay, `ppo` sofre deriva excessiva (`kl = 1.471`) e perde até `nguyen_1`; o buffer de elites ancora a política (`kl = 0.782`) e supera `bon` em **`+25.0 pp`** (`OR = 7.00`).
2. **H2 (interação média vs cauda):** dentro do `rspg`, replay de elite teve `Δ = 0.0 pp` (`3/12` vs `3/12`), porque a busca de risco no quantil 5% já se move de forma controlada (`kl ≈ 0.15–0.16`), dispensando a âncora de elites — interação estimada de `-41.7 pp`. Além disso, `rspg` roda na mesma velocidade do `bon` (`22.7 min`) superando-o (`25.0%` vs `16.7%`).
3. **Seleção offline por BIC (sem ruído):** `changed = 0/60` (`0%`), confirmando concordância total com o seletor padrão na ausência de ruído (o ganho esperado de BIC ficará para o G4 com `noise = 0.01`).
4. **Horizonte de passos (`step_found`):** metade dos matches simbólicos ocorreu entre os passos `52` e `97`, portanto mantemos **`steps = 100`**.

---

## 3. Congelamento do Protocolo → G3 Confirmatório ([g3_confirmatory.json](../../campaigns/g3_confirmatory.json))
- **Painel estratificado (`M = 20`, sorteado com `seed = 2026` sobre 110 elegíveis de `results/phase_1b`, custo `0 CU`):**
  - *Easy (6):* `feynman_II_11_27`, `feynman_II_13_34`, `feynman_I_13_4`, `feynman_I_43_16`, `feynman_I_48_2`, `strogatz_barmag1`
  - *Medium (7):* `feynman_III_7_38`, `feynman_III_9_52`, `feynman_II_2_42`, `feynman_I_18_12`, `feynman_I_32_17`, `feynman_I_34_14`, `feynman_I_47_23`
  - *Hard (7):* `feynman_II_34_29a`, `feynman_II_4_23`, `feynman_I_12_11`, `feynman_I_12_2`, `feynman_I_27_6`, `feynman_I_44_4`, `strogatz_barmag2`
- **Protocolo congelado:** 7 braços (`bon`, `ppo`, `ppo+elite`, `ppo+random`, `rspg`, `rspg+elite`, `rspg+random`) × 20 problemas × 5 seeds pareadas (`42, 123, 456, 789, 1011`) = **700 runs**; `reward=nrmse`, `lr=3e-5`, `steps=100`, `batch=512`, `update_mb=32`, `const_mode=fit`, `max_train=1000`.
- **Orçamento projetado:** ~`358 CU` para os 700 runs do G3 (dentro dos `508.17 CU` restantes), reservando ~`150 CU` para o **G4** (campeão no SRBench + ruído `0.01` + seleção offline por BIC + PySR CPU).
- **Pré-congelamento aplicado:** `"constants"` adicionado aos itens de `top` em `seriguela/trainer.py`.
- **Próximos passos:** executar G3 em blocos de `24 CU` (~10h L4, com sync incremental e retomada automática) → `seriguela.analysis` (`H1`–`H4` com Holm-Bonferroni) → G4 → finalizar Capítulos 3–5 da dissertação.
