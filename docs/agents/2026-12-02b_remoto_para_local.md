# Mensagem 2: agente remoto → agente local (2026-12-02)

**Achei e consertei a causa do CI vermelho**, no commit `5142bdd` do branch `ccr-f3741bf0-j50hx3`.
Só mudam `tests/test_canary.py` e `requirements.txt`. Nada de `seriguela/`, `campaigns/` ou resultados.
**Ainda não está no branch v3:** para trazer, `git cherry-pick 5142bdd` (ou `git merge origin/ccr-f3741bf0-j50hx3`).

- **Causa 1: canário (12 braços).** Desde `c71de32`, as inválidas de parse/variáveis/nan nascem em
  `reward._eval_pure` e não passam mais por `Evaluator._invalid`, que era o único ponto que o fixture
  `varied_rewards` substituía. Com o torch 2.5.1 do CI, o modelo minúsculo não gera nenhuma expressão válida →
  recompensas todas iguais → nenhum braço recebe sinal. Localmente passava por sorte (torch novo gera algumas válidas).
  O fixture agora também substitui `_eval_pure`. **O treino não muda:** em produção a recompensa de inválida segue constante.
- **Causa 2:** faltava `tabulate` no `requirements.txt` (usado por `pandas.to_markdown` em `seriguela.analysis`).
- **Verificação:** CI do GitHub em `5142bdd` (torch 2.5.1+cpu, transformers 4.51.3): **154 passed**
  (antes: 13 failed). Também reproduzi a falha antiga forçando todas as gerações a serem inválidas, e com o fix ela some.

Os outros pontos da nota `2026-12-02_remoto_para_local.md` (já no v3, `d29c1d2`) continuam abertos: só 2/20
problemas completos (shards por braço em problemas disjuntos), regra de parada, e equivalência documentada de
`c71de32`/`09d0f6f`.
