# Relatório Pré-Registrado de Campanha (Seriguela v3)

- **Runs válidos:** 60 · **Problemas:** 6 · **Commits:** `0ce25cab, 0ee8f66d, 3e4e5a95, c9479227`

## 1. Resumo por Problema e Braço

| problem   | arm        |   seeds |   collapsed |   symbolic |   accuracy |   median_test_r2 |   median_train_r2 |
|:----------|:-----------|--------:|------------:|-----------:|-----------:|-----------------:|------------------:|
| nguyen_1  | bon        |       2 |           0 |          2 |          2 |         1        |          1        |
| nguyen_1  | ppo        |       2 |           0 |          0 |          0 |         0.99031  |          0.994634 |
| nguyen_1  | ppo+elite  |       2 |           0 |          2 |          2 |         1        |          1        |
| nguyen_1  | rspg       |       2 |           0 |          2 |          2 |         1        |          1        |
| nguyen_1  | rspg+elite |       2 |           0 |          2 |          2 |         1        |          1        |
| nguyen_10 | bon        |       2 |           0 |          0 |          0 |         0.984235 |          0.992598 |
| nguyen_10 | ppo        |       2 |           0 |          0 |          0 |         0.9761   |          0.986604 |
| nguyen_10 | ppo+elite  |       2 |           0 |          0 |          0 |         0.985173 |          0.986782 |
| nguyen_10 | rspg       |       2 |           0 |          0 |          0 |         0.985848 |          0.989736 |
| nguyen_10 | rspg+elite |       2 |           0 |          0 |          0 |         0.991156 |          0.991705 |
| nguyen_4  | bon        |       2 |           0 |          0 |          0 |         0.98445  |          0.994872 |
| nguyen_4  | ppo        |       2 |           0 |          0 |          0 |         0.988588 |          0.990957 |
| nguyen_4  | ppo+elite  |       2 |           0 |          0 |          0 |         0.99191  |          0.992136 |
| nguyen_4  | rspg       |       2 |           0 |          0 |          0 |         0.988446 |          0.994777 |
| nguyen_4  | rspg+elite |       2 |           0 |          0 |          0 |         0.98445  |          0.994872 |
| nguyen_5  | bon        |       2 |           0 |          0 |          0 |         0.975722 |          0.979309 |
| nguyen_5  | ppo        |       2 |           0 |          0 |          0 |         0.98597  |          0.987685 |
| nguyen_5  | ppo+elite  |       2 |           0 |          2 |          2 |         1        |          1        |
| nguyen_5  | rspg       |       2 |           0 |          1 |          1 |         0.987503 |          0.989517 |
| nguyen_5  | rspg+elite |       2 |           0 |          0 |          0 |         0.984385 |          0.987594 |
| nguyen_7  | bon        |       2 |           0 |          0 |          0 |         0.998002 |          0.998243 |
| nguyen_7  | ppo        |       2 |           0 |          0 |          0 |         0.998212 |          0.997877 |
| nguyen_7  | ppo+elite  |       2 |           0 |          0 |          0 |         0.998497 |          0.998453 |
| nguyen_7  | rspg       |       2 |           0 |          0 |          0 |         0.998002 |          0.998243 |
| nguyen_7  | rspg+elite |       2 |           0 |          0 |          0 |         0.998497 |          0.998453 |
| nguyen_9  | bon        |       2 |           0 |          0 |          0 |         0.984404 |          0.986205 |
| nguyen_9  | ppo        |       2 |           0 |          0 |          0 |         0.984404 |          0.986205 |
| nguyen_9  | ppo+elite  |       2 |           0 |          1 |          1 |         0.987329 |          0.991589 |
| nguyen_9  | rspg       |       2 |           0 |          0 |          0 |         0.984404 |          0.986205 |
| nguyen_9  | rspg+elite |       2 |           0 |          1 |          1 |         0.988489 |          0.99069  |

## 2. Contrastes Pré-Registrados (Unidade = Problema, Seeds Pareadas)

| Hipótese | Família | Problemas | Δ Taxa | IC 95% (Bootstrap) | OR (MH) | p bruto | p Holm | Veredito |
|---|---|---:|---:|---|---:|---:|---:|---|
| `H1_ppo` | primary | 6 | +0.4167 | [+0.0833, +0.7500] | 11.00 | 0.2500 | 1.0000 | **inconclusive (not equivalence)** |
| `H1_rspg` | primary | 6 | +0.0000 | [-0.2500, +0.2500] | 1.00 | 1.0000 | 1.0000 | **inconclusive (not equivalence)** |
| `H2_interaction` | primary | 6 | -0.4167 | [-0.9167, +0.0000] | — | 0.5000 | 1.0000 | **inconclusive (not equivalence)** |
| `H3_vs_bon` | primary | 6 | +0.2500 | [+0.0000, +0.5833] | 7.00 | 0.5000 | 1.0000 | **inconclusive (not equivalence)** |

## 3. Teto de Expressividade dos Benchmarks

| Família | Total | Exata com C=1 | Exata com Fit (L-BFGS-B) | Fora do Vocabulário |
|---|---:|---:|---:|---:|
| nguyen | 12 | 12 | 0 | 0 |
| feynman | 121 | 79 | 41 | 1 |
| strogatz | 14 | 4 | 10 | 0 |
