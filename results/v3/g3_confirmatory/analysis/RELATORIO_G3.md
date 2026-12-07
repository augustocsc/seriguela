# G3 confirmatório: resultado da análise pré-registrada

Data: 2026-12-07. Dados: 700/700 runs válidos em `results/v3/g3_confirmatory`
(20 problemas Feynman/Strogatz × 7 braços × 5 seeds pareadas; 100 passos × 512
amostras = 51.200 amostras por run em todos os braços; recompensa nrmse;
`const_mode: fit`; lr 3e-5).

Análise: `python -m seriguela.analysis results/v3/g3_confirmatory --allow_mixed --metric <m>`
(protocolo de `docs/reports/PLANO_V3_2026-11.md` §6.4: unidade = problema, IC 95% por
bootstrap de problemas, permutação de sinais pareados, Mantel-Haenszel, Holm sobre as
6 hipóteses primárias). Figuras e tabelas: `make_figs.py` → `figs/`, `tabelas.md`.

## 1. Procedência (por que `--allow_mixed` é válido)

Os runs vêm de 39 commits (checkpoints de sincronização das campanhas). Todos têm
`dirty = false` e a mesma configuração comum. Entre o commit mais antigo
(`89b7d65`, 28/nov) e o mais novo (`9f8f3ae`, 4/dez), o código de treino e avaliação
mudou em quatro commits:

| Commit | Mudança | Efeito nos resultados |
|---|---|---|
| `80dca66` | procedência: resultados versionados não marcam a árvore suja | nenhum |
| `c71de32` | L-BFGS-B em paralelo | nenhum (idêntico bit a bit, declarado e testado no commit) |
| `09d0f6f` | minibatches do update ordenados por comprimento | só a ordem da soma em ponto flutuante: o gradiente é acumulado sobre todos os minibatches com pesos globais e há um único passo do otimizador por época (`trainer._update`) |
| `5142bdd` | canário de CI e `requirements.txt` | nenhum |

O `bon` (sem update) rodou inteiro antes de `09d0f6f`; os braços com update ficaram
~25–45% antes e o resto depois.

## 2. Contrastes pré-registrados

Métrica primária: recuperação simbólica exata.

| Hipótese | Contraste | Δ (pp) | IC 95% | p bruto | p Holm | Veredito |
|---|---|---:|---|---:|---:|---|
| H1_ppo | ppo+elite − ppo | +7 | [−1, +16] | 0,20 | 0,80 | inconclusivo |
| H1_rspg | rspg+elite − rspg | +4 | [−1, +10] | 0,37 | 1,00 | inconclusivo |
| H2 | interação sinal × replay | −3 | [−12, +7] | 0,70 | 1,00 | inconclusivo |
| H3 | ppo+elite − bon | +14 | [+3, +26] | 0,046 | 0,23 | inconclusivo |
| H4_ppo | ppo+elite − ppo+random | +16 | [+6, +27] | 0,016 | 0,096 | inconclusivo |
| H4_rspg | rspg+elite − rspg+random | +2 | [−4, +8] | 0,75 | 1,00 | inconclusivo |

Secundária (R² de teste ≥ 0,99): H3 +25 pp [+10, +42], p bruto 0,015, p Holm 0,092;
H4_ppo +19 pp [+7, +32], p Holm 0,092; demais inconclusivos.

**Nenhuma hipótese sobrevive à correção de Holm.** Pela regra pré-registrada, isso é
"inconclusivo", nunca "equivalente". H3 e H4_ppo têm IC bootstrap fora do zero e
p bruto < 0,05: a direção é consistente, mas a evidência não atinge o limiar
confirmatório.

## 3. Por que o teste não fecha: poder

- 11 dos 20 problemas não são resolvidos por nenhum braço, e só 7 problemas diferem
  entre `ppo+elite` e `bon`. Na prática, o teste tem 7 unidades informativas.
- Com a variância observada, detectar o efeito de H3 (14 pp) com poder de 80% exige
  ~29 problemas a α = 0,05 e ~45 sob a correção de Holm; H4_ppo, ~19 e ~30. O painel
  tinha 20 (o plano previa "cerca de 24").

## 4. Taxas por braço

Recuperação exata (média por problema, IC 95%): bon 18% [6, 32]; ppo 25% [10, 41];
**ppo+elite 32% [15, 50]**; ppo+random 16% [7, 26]; rspg 13% [4, 24];
rspg+elite 17% [6, 29]; rspg+random 15% [5, 26]. Ver `figs/taxa_por_braco.png` e
`figs/exatos_por_problema.png`.

## 5. Ameaças à validade

1. **Hardware não balanceado.** `bon` 100% em L4; braços `ppo` ~50% L4 e ~45% A100;
   braços `rspg` ~85–90% em T4. O orçamento de amostras é igual, mas a GPU muda a
   aritmética de ponto flutuante. Restrito a runs em L4, H3 fica em +20 pp [+4, +40]
   (exploratório).
2. **Custo de relógio.** Mediana por run: bon 1.724 s; ppo 3.018 s; ppo+elite 3.504 s
   (2,0× o bon); rspg 2.311 s. A comparação é a orçamento de amostras, não de tempo.
3. **Bônus de entropia do rspg.** A sonda `results/v3/probe_rspg_noent`
   (entropy_coef = 0; 3 problemas × 5 seeds pareadas) sobe o rspg de 2/15 para 6/15
   exatos (bon 5/15, ppo 11/15). O resultado do rspg no G3 vale para este bônus de
   entropia, não para a busca de risco em geral. A sonda `probe_rspg_lr3e4` (lr 10×)
   piorou a política.
4. **R² alto sem estrutura correta.** Nos 4 problemas com R² ≈ 1 e 0% exato, as
   expressões são aproximações válidas só no domínio amostrado (v/c ≤ 0,66); o erro
   chega a 18–29% com v/c = 0,9 e a 55–65% com v/c = 0,98
   (`figs/estresse_relativistico.png`). Por isso a métrica primária é a exata.
5. **Teto de expressividade.** Dos 121 Feynman, 79 são exprimíveis com C = 1, 41 só
   com ajuste de constantes e 1 fica fora do vocabulário.

## 6. O que a dissertação pode afirmar

- Afirmação confirmatória: nenhuma hipótese primária foi confirmada sob Holm com
  20 problemas.
- Afirmação descritiva, com IC: com o mesmo orçamento de amostras, `ppo+elite` teve
  a maior taxa de recuperação exata (32%, contra 18% do Best-of-N), e o replay de
  elite superou o replay aleatório em PPO (+16 pp); ambos com p bruto < 0,05 e IC
  fora do zero, mas p Holm entre 0,10 e 0,23.
- O replay aleatório tende a piorar o PPO; o rspg não superou o Best-of-N com o
  bônus de entropia usado.
- Um painel de ~30–45 problemas informativos é o que falta para confirmar H3 e H4
  (trabalho futuro).
