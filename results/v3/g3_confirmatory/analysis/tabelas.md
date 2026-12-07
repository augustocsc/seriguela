## Taxas por braço (média por problema, IC 95% bootstrap)

| metric                      | arm         |   rate |   lo |   hi |
|:----------------------------|:------------|-------:|-----:|-----:|
| Recuperação simbólica exata | bon         |     18 |    6 |   32 |
| Recuperação simbólica exata | ppo         |     25 |   10 |   41 |
| Recuperação simbólica exata | ppo+elite   |     32 |   15 |   50 |
| Recuperação simbólica exata | ppo+random  |     16 |    7 |   26 |
| Recuperação simbólica exata | rspg        |     13 |    4 |   24 |
| Recuperação simbólica exata | rspg+elite  |     17 |    6 |   29 |
| Recuperação simbólica exata | rspg+random |     15 |    5 |   26 |
| R² de teste ≥ 0,99          | bon         |     37 |   18 |   57 |
| R² de teste ≥ 0,99          | ppo         |     58 |   38 |   79 |
| R² de teste ≥ 0,99          | ppo+elite   |     62 |   42 |   82 |
| R² de teste ≥ 0,99          | ppo+random  |     43 |   24 |   63 |
| R² de teste ≥ 0,99          | rspg        |     43 |   28 |   57 |
| R² de teste ≥ 0,99          | rspg+elite  |     40 |   26 |   54 |
| R² de teste ≥ 0,99          | rspg+random |     41 |   27 |   55 |

## Hardware por braço (% dos runs)

| arm         |   A100 |   L4 |   T4 |
|:------------|-------:|-----:|-----:|
| bon         |      0 |  100 |    0 |
| ppo         |     46 |   53 |    1 |
| ppo+elite   |     45 |   52 |    3 |
| ppo+random  |     43 |   53 |    4 |
| rspg        |      0 |   15 |   85 |
| rspg+elite  |      2 |   10 |   88 |
| rspg+random |      0 |   10 |   90 |

## Tempo de relógio mediano por run (s)

| arm         |   segundos |
|:------------|-----------:|
| bon         |       1724 |
| ppo         |       3018 |
| ppo+elite   |       3504 |
| ppo+random  |       3276 |
| rspg        |       2311 |
| rspg+elite  |       2548 |
| rspg+random |       2456 |

## Poder: problemas necessários para o efeito observado (80%)

| contrast         |   delta |    sd |   n_alpha05 |   n_holm |   informative |
|:-----------------|--------:|------:|------------:|---------:|--------------:|
| H3_vs_bon        |    0.14 | 0.268 |          29 |       45 |             7 |
| H4_ppo_mechanism |    0.16 | 0.248 |          19 |       30 |             7 |
| H1_ppo           |    0.07 | 0.198 |          63 |       97 |             7 |
