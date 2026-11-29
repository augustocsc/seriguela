# Relatório de Handoff e Operação Remota Autônoma — Seriguela v3

**Data do Handoff:** 2026-11-29
**Repositório:** `https://github.com/augustocsc/seriguela`
**Branch ativo (v3):** `claude/parecer-academico-analise-d028ed` *(IMPORTANTE: a `main` ainda é legado v2; TODO o trabalho v3 e os resultados vivem neste branch!)*
**Documentos de referência no repositório:**
- Plano experimental mestre: [PLANO_V3_2026-11.md](PLANO_V3_2026-11.md)
- Regras científicas inegociáveis: [CLAUDE.md](../../CLAUDE.md)
- Log de progresso e orçamento: [PROGRESSO_V3.md](PROGRESSO_V3.md)
- Auditoria SFT & dataset 682K: [SFT_AND_DATASET_AUDIT_2026-11.md](SFT_AND_DATASET_AUDIT_2026-11.md)
- Relatório estatístico do piloto G2 (60/60): [G2_DEV_PANEL_REPORT.md](G2_DEV_PANEL_REPORT.md)

---

## 0. MODO ATIVO AGORA: GitHub Actions Autônomo (Nuvem 24/7, PC Desligado!)

> **ATENÇÃO PARA QUALQUER AGENTE OU SESSÃO FUTURA:** A campanha **`g3_confirmatory.json`** já está configurada e rodando **automaticamente no GitHub Actions** (`.github/workflows/colab_campaign.yml`, registrado em `main` e operando sobre `claude/parecer-academico-analise-d028ed`). **ANTES de abrir qualquer sessão Colab manual, sempre faça `git pull` e cheque se há um job do GitHub Actions em andamento!**

### Como checar o andamento e puxar os novos resultados (para qualquer agente):
```bash
# 1. SEMPRE puxar os commits incrementais feitos pelo GitHub Actions neste branch:
git fetch origin
git checkout claude/parecer-academico-analise-d028ed
git pull --rebase origin claude/parecer-academico-analise-d028ed

# 2. Ver quantos runs de G3 já foram salvos no repositório (de 700):
python -m seriguela.campaign status campaigns/g3_confirmatory.json
python -m seriguela.campaign plan campaigns/g3_confirmatory.json

# 3. Checar se há um bloco do GitHub Actions rodando/na fila agora:
gh run list -R augustocsc/seriguela --workflow colab_campaign.yml -L 5
# Ver logs ao vivo do job atual:
# gh run view <RUN_ID> -R augustocsc/seriguela --log

# 4. (Se colab-cli estiver instalado) conferir saldo de CUs e sessões ativas:
colab usage
colab sessions
```

### Como o GitHub Actions funciona sozinho:
- Dispara por `schedule` (`7 */2 * * *`) + `workflow_dispatch`, com `concurrency: { group: seriguela-colab-v3, cancel-in-progress: false }` (nunca abre 2 sessões simultâneas; emenda blocos seguidos de **`12.5 CU` / ~5,1h** na L4 com `--parallel 2`).
- A cada **8 runs concluídos** e ao fim de cada bloco (`if: always()`), faz `git commit + git push` automático de `results/v3/` para `claude/parecer-academico-analise-d028ed` e garante `python -m seriguela.colab down` (`colab stop`).
- Para sozinho quando atingir `700/700` (gerando automaticamente `docs/reports/G3_CONFIRMATORY_REPORT.md` e `g3_offline_bic.csv`), quando o saldo baixar de `--min_balance_cu 70.0`, ou se houver qualquer falha real de run (`failures != []`).
- Para disparar um bloco manualmente pela CLI se a fila estiver vazia:
  `gh workflow run colab_campaign.yml -R augustocsc/seriguela`

---

## 1. Filosofia e Regras Inegociáveis

1. **Diretriz central do projeto:** *obter o melhor resultado científico e metodológico possível otimizando ao máximo os recursos computacionais (Compute Units do Colab).*
2. **Nunca desperdiçar CUs:**
   - Sempre operar com `--budget_cu` explícito e `--min_balance_cu` (no modo `loop`).
   - Sempre verificar `colab usage` (`Active assignments: 0` e `Usage rate: 0.00/hr`) ao final ou em caso de interrupção.
   - Nunca rodar em loop cego se um run falhar por erro de código ou *tripwire* (`seriguela.colab loop` já para imediatamente com código `2` se `failures` não estiver vazio).
3. **Persistência remota obrigatória (Git + opcional Drive/rclone):**
   - **Jamais deixar resultados apenas no disco local da máquina orquestradora.**
   - Sempre passar **`--git_push` (`--git_push_every 10`)** nos comandos `seriguela.colab run` / `seriguela.colab loop`, além de `--rclone_dest gdrive:seriguela_v3` se o `rclone` estiver configurado. Assim, a cada 10 runs concluídos **e** ao fim de cada bloco, os `seed_*.json` são commitados e enviados ao GitHub automaticamente.
   - Atualizar [PROGRESSO_V3.md](PROGRESSO_V3.md) e dar `git push` a cada marco relevante.
4. **Rigor científico (`CLAUDE.md`):**
   - **O código e hiperparâmetros do G3 já estão CONGELADOS** desde `89b7d65` (`git diff 89b7d65..HEAD -- seriguela/trainer.py seriguela/reward.py seriguela/policy.py seriguela/advantages.py seriguela/symbolic.py campaigns/g3_confirmatory.json` deve permanecer vazio até o fim do G3!).
   - Nunca desativar *tripwires*; nunca ler o conjunto de teste fora de `_finalize`; nunca concluir equivalência a partir de $p > 0{,}05$.
   - Ao rodar `seriguela.collect` ou `seriguela.analysis` sobre `results/v3/g3_confirmatory`, passar `--allow_mixed` (pois os commits intermediários de backup alteram apenas `results/v3/` e `docs/reports/`, nunca o código de treino).

---

## 2. Histórico Completo até Aqui (O que já está pronto e salvo no Git)

Todos os **167 arquivos `seed_*.json`** (~10,8 MB) gerados até aqui já estão versionados em `results/v3/` no branch `claude/parecer-academico-analise-d028ed`:

1. **Auditoria e Correções Estruturais v3 (`137/137` testes `pytest` verdes):**
   - `advantages.compute_with_replay` (replay nunca sequestra quantil do `rspg` nem baseline do `ppo`), `approx_kl` k3 não-negativo, `symbolic_match` com arredondamento SRBench de 3 algarismos significativos para `--const_mode fit`, `srbench_truth` oficial para 121 Feynman + 14 Strogatz, `OPERATORS` alinhado aos 13 operadores do SFT, download atômico por PID do PMLB (`data.py`), `OMP_NUM_THREADS=1` contra contenção de CPU no L-BFGS-B.
   - Capítulos §§3.2 e 3.3 da dissertação (`dissertation/chapters/3.materials_and_methods.tex`) já reescritos com dados 100% auditados dos 6 modelos HF e das 758.255 expressões.
2. **G2-A (`g2a_r2` vs `g2a_nrmse`, 24/24 runs):**
   - Fechou a Decisão 6: **`reward = nrmse`** venceu claramente (`r2` zerava 99,8% do batch em `nguyen_5`; `nrmse` derrubou `zero_reward_frac` para `12,8%`).
3. **G2-B (`g2b_lr3e5`, 8/8 runs):**
   - Calibrou **`lr = 3e-5`** (`lr = 5e-6` deixava a política quase congelada com `kl ~ 0.003–0.036`; `lr = 3e-5` desbloqueou `4/8` matches simbólicos exatos).
4. **G2 Completo (`g2_dev_panel`, 60/60 runs em 6 problemas Nguyen × 5 braços × 2 seeds):**
   - `bon`: `2/12` (`16,7%`), `ppo` (sem replay): `0/12` (`0,0%`, deriva excessiva `kl = 1.471`), **`ppo+elite`: `5/12` (`41,7%`, `kl = 0.782`, `+41,7 pp` vs `ppo`, `OR = 11.00`; `+25,0 pp` vs `bon`, `OR = 7.00`)**, `rspg`: `3/12` (`25,0%`), `rspg+elite`: `3/12` (`25,0%`) — confirmando no dev tanto **H1** (replay ancora PPO) quanto **H2** (interação média vs cauda) e **H3** (`ppo+elite > bon`).
   - Seleção offline por **BIC** pré-registrada em `seriguela/analysis.py` (`offline_bic_summary`, custo `0 CU`).
5. **G3 Confirmatório (`campaigns/g3_confirmatory.json`) — EM ANDAMENTO (`67/700` concluídos):**
   - `M = 20` problemas Feynman/Strogatz estratificados por dificuldade do BoN (`seed = 2026`: 6 *easy*, 7 *medium*, 7 *hard*) × 7 braços (`bon`, `ppo`, `ppo+elite`, `ppo+random`, `rspg`, `rspg+elite`, `rspg+random`) × 5 seeds pareadas (`42, 123, 456, 789, 1011`) = **700 runs**.
   - **Status exato da pausa:** `67/700` runs concluídos e salvos em `results/v3/g3_confirmatory/` (0 falhas, 0 colapsos).
   - **Lição operacional de paralelismo na L4:** `--parallel 4` dá OOM (`22.2 > 22.03 GiB`); `--parallel 3` sofre contenção de CPU no L-BFGS-B (`0,722 CU/run`); **`--parallel 2` é o ponto ótimo (`0,584 CU/run`)** — **usar sempre `--parallel 2` na L4!**
   - **Saldo atual do Google Colab:** **`464.93 CU`** (`Active assignments: 0`, `Usage rate: 0.00/hr`).

---

## 3. Configuração da Máquina Remota e Credenciais (Passo a Passo)

> **Segurança:** nenhum token ou chave secreta está escrito neste documento ou versionado no Git. Configure-os na máquina remota seguindo exatamente os passos abaixo.

### 3.1 Clonar o repositório no branch correto e preparar Python
```bash
git clone -b claude/parecer-academico-analise-d028ed https://github.com/augustocsc/seriguela.git
cd seriguela

# Instalar uv (se ainda não houver)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Criar venv local (usado apenas para pytest/orquestração/análise; a GPU roda no Colab!)
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install "transformers>=4.51" "peft>=0.15" "sympy>=1.13.1" "scipy>=1.11" "pandas>=2.2" "pytest>=8" tabulate

# Validar suite offline (deve passar 100% em < 60s)
python -m pytest -q
```

### 3.2 Autenticar Git (obrigatório para `--git_push` funcionar sozinho!)
Configure push sem prompt interativo para `https://github.com/augustocsc/seriguela`:
```bash
git config user.name "Augusto Cesar"
git config user.email "augustocsc@users.noreply.github.com"

# Opção recomendada: GitHub CLI
gh auth login
gh auth setup-git

# Teste rápido de permissão de push (dry-run):
git push --dry-run origin claude/parecer-academico-analise-d028ed
```

### 3.3 Instalar e autenticar `google-colab-cli` em Linux Headless (CRÍTICO!)
Em servidores Linux sem interface gráfica (SSH/headless), o `keyring` padrão do D-Bus/GNOME costuma estar ausente ou travado. **Instale com `keyrings.alt` e fixe a variável `PYTHON_KEYRING_BACKEND`** no `~/.bashrc` (e na sessão `tmux`):
```bash
uv tool install --with keyrings.alt "google-colab-cli==0.8.0"

echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
echo 'export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring' >> ~/.bashrc
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

# Disparar o fluxo OAuth2 remoto (imprime uma URL https://accounts.google.com/...):
# Abra a URL em qualquer navegador (celular/notebook), aprove com a conta que tem as 464.93 CUs,
# copie o código exibido na página do Google e cole no terminal:
colab usage
```
- **Verificação:** `colab usage` deve imprimir `Current balance: 464.93 compute units`, `Usage rate: 0.00/hr`, `Active assignments: 0`, e repetir `colab usage` uma segunda vez **não deve** pedir login novamente.
- *(Alternativa caso prefira Google Cloud SDK)*: `gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` e usar `--auth=adc`.

### 3.4 Arquivo `~/.tokens.txt` (HuggingFace / RunPod reserva)
Crie `~/.tokens.txt` com permissão restrita (`chmod 600 ~/.tokens.txt`) apenas se precisar subir backups no HuggingFace ou acionar o fallback RunPod (`seriguela.pod`):
```ini
huggingface = hf_SEU_TOKEN_AQUI
wandb = SEU_TOKEN_AQUI
runpod = rpa_SEU_TOKEN_AQUI
```
```bash
chmod 600 ~/.tokens.txt
```

### 3.5 (Opcional, recomendado como 2ª cópia remota) Google Drive via `rclone`
Como `colab drivemount` exige interação na VM e não funciona *headless*, a forma limpa de espelhar no Google Drive a partir da máquina remota é via `rclone`:
```bash
sudo apt-get update && sudo apt-get install -y rclone
rclone config   # criar remote chamado "gdrive" (tipo "drive", escopo "drive", modo headless auth)
rclone mkdir gdrive:seriguela_v3
```
Depois basta acrescentar `--rclone_dest gdrive:seriguela_v3` ao comando `seriguela.colab loop`.

---

## 4. Roteiro Operacional Autônomo (Passo a Passo até o Fim da Tese)

### Passo 1 — Conferir que os 67/700 runs do G3 estão presentes
```bash
python -m seriguela.campaign plan campaigns/g3_confirmatory.json
# Esperado: "g3_confirmatory: 700 runs, 633 pendentes -> results/v3/g3_confirmatory"
```

### Passo 2 — Rodar o G3 Confirmatório em `tmux` com Backup Automático no GitHub/Drive
O comando `seriguela.colab loop` executa blocos de `24 CU` (~10h de L4 cada), faz download incremental a cada run concluído, faz **`git commit + git push` automático a cada 10 runs novos e ao final de cada bloco**, aguarda 10 min automaticamente se o Colab responder `503 Service Unavailable`, garante `colab stop` em `finally`, e **para sozinho** quando:
- fechar `700/700` (`outcome = "complete"`), **ou**
- o saldo chegar na reserva mínima (`--min_balance_cu 70`, guardando CUs para o G4), **ou**
- qualquer run tiver falha real (`outcome = "run_failure"`, protegendo o orçamento).

```bash
tmux new -s seriguela
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

python -m seriguela.colab loop campaigns/g3_confirmatory.json \
  --gpu L4 \
  --budget_cu 24 \
  --min_balance_cu 70 \
  --parallel 2 \
  --skip_canary \
  --git_push \
  --git_push_every 10 \
  2>&1 | tee -a g3_loop.log
# (adicione --rclone_dest gdrive:seriguela_v3 se configurou rclone)
```

> **Nota sobre orçamento do G3:** caso o saldo chegue a `--min_balance_cu 70` antes de 700/700 (estimativa para os 633 runs restantes em `--parallel 2` com `OMP_NUM_THREADS=1` é de ~380–450 CUs):
> 1. **Não altere o protocolo.** Como a fila de `g3_confirmatory.json` roda problema por problema dentro de cada célula, verifique quantos problemas já têm todos os 7 braços × 5 seeds completos (`seriguela.analysis` opera apenas sobre células pareadas completas!).
> 2. Se faltarem poucos CUs para fechar G3 + G4, use o fallback RunPod já pronto (`python -m seriguela.pod ...`, RTX 3090 ~US$ 0,22/h, documentado em `seriguela/pod.py`) ou ajuste `--min_balance_cu` conforme decisão do autor.

### Passo 3 — Rodar a Análise Estatística Pré-Registrada do G3 (`0 CU`)
Assim que `g3_confirmatory` concluir:
```bash
python -m seriguela.analysis results/v3/g3_confirmatory \
  --allow_mixed \
  --md docs/reports/G3_CONFIRMATORY_REPORT.md \
  --html outputs/G3_CONFIRMATORY_REPORT.html \
  --json docs/reports/g3_confirmatory_stats.json

# Seleção offline complementar por BIC (0 CU):
python -c "
from pathlib import Path
from seriguela.analysis import offline_bic_summary
df = offline_bic_summary(Path('results/v3/g3_confirmatory'))
print('Changed by BIC:', int(df['changed'].sum()), '/', len(df))
df.to_csv('docs/reports/g3_offline_bic.csv', index=False)
"

git add docs/reports/
git commit -m "docs(g3): add confirmatory statistical report and offline BIC summary"
git push origin claude/parecer-academico-analise-d028ed
```

### Passo 4 — G4 (Comparação Externa no SRBench + Ruído `0.01` + PySR em CPU)
1. Identificar o braço campeão confirmado no G3 (tendência pelo G2: `ppo+elite`, ou `rspg` se empatar com custo 3,5× menor).
2. Criar `campaigns/g4_srbench.json` apenas com o campeão (conforme §6.5 de [PLANO_V3_2026-11.md](PLANO_V3_2026-11.md): problemas SRBench com `const_mode="fit"`, `max_train=1000`, `noise=0.0` e subpainel com `noise=0.01`, rodando `offline_bic_summary` sobre os runs com ruído!).
3. Rodar o baseline `PySR` na própria CPU da máquina remota (`0 CU` de GPU!) sob o mesmo orçamento de avaliações (`51.200` avaliações, `max_train=1000`).
4. Sempre usar `--git_push` para salvar cada lote no GitHub.

### Passo 5 — Fechamento da Dissertação
1. Atualizar `dissertation/chapters/3.materials_and_methods.tex` (§§3.4–3.6 com o protocolo v3 congelado; §§3.2–3.3 já estão prontos!), `4.results.tex` (tabelas e contrastes H1–H4 do G3, G2 como calibração, G4 + seleção offline por BIC) e `5.discussion.tex` (incluindo ameaças à validade).
2. Validar LaTeX com `python dissertation/figures_src/check_tex.py` (0 erros).
3. Commitar, dar `git push` e abrir PR / fazer merge de `claude/parecer-academico-analise-d028ed` em `main`.

---

## 5. Comandos de Emergência (Segurança de CUs)
Se precisar interromper qualquer execução manualmente:
```bash
# 1. Encerrar imediatamente qualquer VM ativa no Colab:
python -m seriguela.colab down
colab sessions
colab usage   # DEVE mostrar Active assignments: 0 e Usage rate: 0.00/hr!

# 2. Salvar quaisquer resultados locais pendentes no GitHub:
git add results/v3 docs/reports/PROGRESSO_V3.md
git commit -m "results: manual checkpoint before stop" && git push origin HEAD
```
