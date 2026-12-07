# Relatório Pré-Registrado de Campanha (Seriguela v3)

- **Runs válidos:** 700 · **Problemas:** 20 · **Commits:** `009aed31, 03c0b3d6, 11fbd6b4, 19cd0b4c, 23d38e41, 269b23a1, 383eb18e, 413d2cc7, 4797a7da, 5d454180, 5f91f699, 64a73258, 686632ee, 75f27d53, 7f75a12f, 80dca66f, 836265b7, 89b7d657, 8a5441b4, 8a6384d5, 9a2e5b73, 9aa4ebb6, 9f43f423, 9f8f3aeb, a54b6026, af62f3ed, b5588eb5, b5a76845, bdfa8cfc, c37a9a9f, c5fb3106, cbcbaf24, ced2c9b0, dc66eade, e633de22, ec29233c, f25a522a, f4cdfdba, fb4faf12`

## 1. Resumo por Problema e Braço

| problem           | arm         |   seeds |   collapsed |   symbolic |   accuracy |   median_test_r2 |   median_train_r2 |
|:------------------|:------------|--------:|------------:|-----------:|-----------:|-----------------:|------------------:|
| feynman_III_7_38  | bon         |       5 |           0 |          3 |          5 |         1        |          1        |
| feynman_III_7_38  | ppo         |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_III_7_38  | ppo+elite   |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_III_7_38  | ppo+random  |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_III_7_38  | rspg        |       5 |           0 |          1 |          3 |         1        |          1        |
| feynman_III_7_38  | rspg+elite  |       5 |           0 |          2 |          3 |         1        |          1        |
| feynman_III_7_38  | rspg+random |       5 |           0 |          1 |          3 |         1        |          1        |
| feynman_III_9_52  | bon         |       5 |           0 |          0 |          0 |         0.313509 |          0.325593 |
| feynman_III_9_52  | ppo         |       5 |           0 |          0 |          0 |         0.342904 |          0.36434  |
| feynman_III_9_52  | ppo+elite   |       5 |           0 |          0 |          0 |         0.339066 |          0.369689 |
| feynman_III_9_52  | ppo+random  |       5 |           0 |          0 |          0 |         0.342904 |          0.36434  |
| feynman_III_9_52  | rspg        |       5 |           0 |          0 |          0 |         0.40579  |          0.416003 |
| feynman_III_9_52  | rspg+elite  |       5 |           0 |          0 |          0 |         0.340225 |          0.367725 |
| feynman_III_9_52  | rspg+random |       5 |           0 |          0 |          0 |         0.34016  |          0.317818 |
| feynman_II_11_27  | bon         |       5 |           0 |          0 |          0 |         0.98619  |          0.985049 |
| feynman_II_11_27  | ppo         |       5 |           0 |          0 |          4 |         0.999156 |          0.999267 |
| feynman_II_11_27  | ppo+elite   |       5 |           0 |          0 |          5 |         0.999996 |          0.999997 |
| feynman_II_11_27  | ppo+random  |       5 |           0 |          0 |          0 |         0.998571 |          0.99869  |
| feynman_II_11_27  | rspg        |       5 |           0 |          0 |          2 |         0.998988 |          0.999077 |
| feynman_II_11_27  | rspg+elite  |       5 |           0 |          0 |          3 |         0.99946  |          0.999441 |
| feynman_II_11_27  | rspg+random |       5 |           0 |          0 |          3 |         0.999016 |          0.999091 |
| feynman_II_13_34  | bon         |       5 |           0 |          0 |          3 |         0.999675 |          0.999662 |
| feynman_II_13_34  | ppo         |       5 |           0 |          0 |          5 |         0.99999  |          0.99999  |
| feynman_II_13_34  | ppo+elite   |       5 |           0 |          0 |          5 |         0.99999  |          0.999991 |
| feynman_II_13_34  | ppo+random  |       5 |           0 |          0 |          3 |         0.999189 |          0.999106 |
| feynman_II_13_34  | rspg        |       5 |           0 |          0 |          3 |         0.999972 |          0.999972 |
| feynman_II_13_34  | rspg+elite  |       5 |           0 |          0 |          2 |         0.997964 |          0.997788 |
| feynman_II_13_34  | rspg+random |       5 |           0 |          0 |          2 |         0.997964 |          0.997788 |
| feynman_II_2_42   | bon         |       5 |           0 |          0 |          0 |         0.851554 |          0.846752 |
| feynman_II_2_42   | ppo         |       5 |           0 |          0 |          0 |         0.757059 |          0.776182 |
| feynman_II_2_42   | ppo+elite   |       5 |           0 |          0 |          0 |         0.809941 |          0.818193 |
| feynman_II_2_42   | ppo+random  |       5 |           0 |          0 |          0 |         0.780585 |          0.777353 |
| feynman_II_2_42   | rspg        |       5 |           0 |          0 |          0 |         0.869294 |          0.874821 |
| feynman_II_2_42   | rspg+elite  |       5 |           0 |          0 |          0 |         0.868624 |          0.874752 |
| feynman_II_2_42   | rspg+random |       5 |           0 |          0 |          0 |         0.868624 |          0.872793 |
| feynman_II_34_29a | bon         |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_II_34_29a | ppo         |       5 |           0 |          5 |          5 |         1        |          1        |
| feynman_II_34_29a | ppo+elite   |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_II_34_29a | ppo+random  |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_II_34_29a | rspg        |       5 |           0 |          0 |          3 |         1        |          1        |
| feynman_II_34_29a | rspg+elite  |       5 |           0 |          2 |          3 |         1        |          1        |
| feynman_II_34_29a | rspg+random |       5 |           0 |          2 |          3 |         1        |          1        |
| feynman_II_4_23   | bon         |       5 |           0 |          1 |          5 |         1        |          1        |
| feynman_II_4_23   | ppo         |       5 |           0 |          5 |          5 |         1        |          1        |
| feynman_II_4_23   | ppo+elite   |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_II_4_23   | ppo+random  |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_II_4_23   | rspg        |       5 |           0 |          1 |          3 |         1        |          1        |
| feynman_II_4_23   | rspg+elite  |       5 |           0 |          1 |          3 |         1        |          1        |
| feynman_II_4_23   | rspg+random |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_12_11   | bon         |       5 |           0 |          0 |          0 |         0.796113 |          0.796997 |
| feynman_I_12_11   | ppo         |       5 |           0 |          0 |          0 |         0.774759 |          0.778303 |
| feynman_I_12_11   | ppo+elite   |       5 |           0 |          0 |          0 |         0.800822 |          0.805881 |
| feynman_I_12_11   | ppo+random  |       5 |           0 |          0 |          0 |         0.798247 |          0.788147 |
| feynman_I_12_11   | rspg        |       5 |           0 |          0 |          0 |         0.894868 |          0.883609 |
| feynman_I_12_11   | rspg+elite  |       5 |           0 |          0 |          0 |         0.883976 |          0.880119 |
| feynman_I_12_11   | rspg+random |       5 |           0 |          0 |          0 |         0.886294 |          0.886991 |
| feynman_I_12_2    | bon         |       5 |           0 |          0 |          0 |         0.87488  |          0.900667 |
| feynman_I_12_2    | ppo         |       5 |           0 |          0 |          5 |         1        |          1        |
| feynman_I_12_2    | ppo+elite   |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_I_12_2    | ppo+random  |       5 |           0 |          1 |          4 |         0.999999 |          0.999999 |
| feynman_I_12_2    | rspg        |       5 |           0 |          0 |          4 |         1        |          1        |
| feynman_I_12_2    | rspg+elite  |       5 |           0 |          0 |          4 |         1        |          1        |
| feynman_I_12_2    | rspg+random |       5 |           0 |          0 |          4 |         1        |          1        |
| feynman_I_13_4    | bon         |       5 |           0 |          0 |          0 |         0.985565 |          0.986394 |
| feynman_I_13_4    | ppo         |       5 |           0 |          0 |          0 |         0.988246 |          0.987542 |
| feynman_I_13_4    | ppo+elite   |       5 |           0 |          0 |          3 |         0.99999  |          0.999991 |
| feynman_I_13_4    | ppo+random  |       5 |           0 |          0 |          0 |         0.965162 |          0.968616 |
| feynman_I_13_4    | rspg        |       5 |           0 |          1 |          5 |         1        |          1        |
| feynman_I_13_4    | rspg+elite  |       5 |           0 |          0 |          3 |         0.999989 |          0.999989 |
| feynman_I_13_4    | rspg+random |       5 |           0 |          0 |          3 |         0.999967 |          0.999969 |
| feynman_I_18_12   | bon         |       5 |           0 |          5 |          5 |         1        |          1        |
| feynman_I_18_12   | ppo         |       5 |           0 |          3 |          5 |         1        |          1        |
| feynman_I_18_12   | ppo+elite   |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_I_18_12   | ppo+random  |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_I_18_12   | rspg        |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_18_12   | rspg+elite  |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_18_12   | rspg+random |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_27_6    | bon         |       5 |           0 |          1 |          1 |         0.986187 |          0.985914 |
| feynman_I_27_6    | ppo         |       5 |           0 |          2 |          4 |         1        |          1        |
| feynman_I_27_6    | ppo+elite   |       5 |           0 |          5 |          5 |         1        |          1        |
| feynman_I_27_6    | ppo+random  |       5 |           0 |          1 |          2 |         0.990178 |          0.989755 |
| feynman_I_27_6    | rspg        |       5 |           0 |          0 |          3 |         1        |          1        |
| feynman_I_27_6    | rspg+elite  |       5 |           0 |          2 |          2 |         0.977419 |          0.97871  |
| feynman_I_27_6    | rspg+random |       5 |           0 |          1 |          3 |         1        |          1        |
| feynman_I_32_17   | bon         |       5 |           0 |          0 |          0 |         0.621468 |          0.665285 |
| feynman_I_32_17   | ppo         |       5 |           0 |          0 |          0 |         0.946659 |          0.957393 |
| feynman_I_32_17   | ppo+elite   |       5 |           0 |          0 |          0 |         0.996712 |          0.997366 |
| feynman_I_32_17   | ppo+random  |       5 |           0 |          0 |          0 |         0.618957 |          0.689501 |
| feynman_I_32_17   | rspg        |       5 |           0 |          0 |          0 |         0.899166 |          0.910076 |
| feynman_I_32_17   | rspg+elite  |       5 |           0 |          0 |          0 |         0.900218 |          0.910909 |
| feynman_I_32_17   | rspg+random |       5 |           0 |          0 |          0 |         0.900167 |          0.910855 |
| feynman_I_34_14   | bon         |       5 |           0 |          0 |          1 |         0.998501 |          0.998516 |
| feynman_I_34_14   | ppo         |       5 |           0 |          0 |          5 |         0.999865 |          0.999912 |
| feynman_I_34_14   | ppo+elite   |       5 |           0 |          0 |          4 |         0.999955 |          0.999955 |
| feynman_I_34_14   | ppo+random  |       5 |           0 |          0 |          2 |         0.998427 |          0.998477 |
| feynman_I_34_14   | rspg        |       5 |           0 |          0 |          3 |         0.999952 |          0.999949 |
| feynman_I_34_14   | rspg+elite  |       5 |           0 |          0 |          2 |         0.998822 |          0.99888  |
| feynman_I_34_14   | rspg+random |       5 |           0 |          0 |          3 |         0.999972 |          0.99997  |
| feynman_I_43_16   | bon         |       5 |           0 |          2 |          2 |         0.963916 |          0.956405 |
| feynman_I_43_16   | ppo         |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_I_43_16   | ppo+elite   |       5 |           0 |          5 |          5 |         1        |          1        |
| feynman_I_43_16   | ppo+random  |       5 |           0 |          2 |          2 |         0.887489 |          0.884668 |
| feynman_I_43_16   | rspg        |       5 |           0 |          4 |          4 |         1        |          1        |
| feynman_I_43_16   | rspg+elite  |       5 |           0 |          4 |          4 |         1        |          1        |
| feynman_I_43_16   | rspg+random |       5 |           0 |          4 |          4 |         1        |          1        |
| feynman_I_44_4    | bon         |       5 |           0 |          0 |          0 |         0.829642 |          0.838394 |
| feynman_I_44_4    | ppo         |       5 |           0 |          0 |          0 |         0.726528 |          0.726878 |
| feynman_I_44_4    | ppo+elite   |       5 |           0 |          0 |          0 |         0.825252 |          0.821703 |
| feynman_I_44_4    | ppo+random  |       5 |           0 |          0 |          0 |         0.731449 |          0.765132 |
| feynman_I_44_4    | rspg        |       5 |           0 |          0 |          0 |         0.834095 |          0.87652  |
| feynman_I_44_4    | rspg+elite  |       5 |           0 |          0 |          0 |         0.834108 |          0.840301 |
| feynman_I_44_4    | rspg+random |       5 |           0 |          0 |          0 |         0.834108 |          0.851419 |
| feynman_I_47_23   | bon         |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_I_47_23   | ppo         |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_I_47_23   | ppo+elite   |       5 |           0 |          4 |          5 |         1        |          1        |
| feynman_I_47_23   | ppo+random  |       5 |           0 |          2 |          5 |         1        |          1        |
| feynman_I_47_23   | rspg        |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_47_23   | rspg+elite  |       5 |           0 |          3 |          3 |         1        |          1        |
| feynman_I_47_23   | rspg+random |       5 |           0 |          1 |          2 |         0.973398 |          0.976003 |
| feynman_I_48_2    | bon         |       5 |           0 |          0 |          5 |         0.999993 |          0.999994 |
| feynman_I_48_2    | ppo         |       5 |           0 |          0 |          5 |         0.999999 |          0.999999 |
| feynman_I_48_2    | ppo+elite   |       5 |           0 |          0 |          5 |         0.999999 |          0.999999 |
| feynman_I_48_2    | ppo+random  |       5 |           0 |          0 |          5 |         0.999996 |          0.999996 |
| feynman_I_48_2    | rspg        |       5 |           0 |          0 |          4 |         0.999994 |          0.999995 |
| feynman_I_48_2    | rspg+elite  |       5 |           0 |          0 |          5 |         0.999995 |          0.999995 |
| feynman_I_48_2    | rspg+random |       5 |           0 |          0 |          5 |         0.999996 |          0.999995 |
| strogatz_barmag1  | bon         |       5 |           0 |          0 |          0 |         0.911188 |          0.936295 |
| strogatz_barmag1  | ppo         |       5 |           0 |          0 |          0 |         0.915612 |          0.925394 |
| strogatz_barmag1  | ppo+elite   |       5 |           0 |          0 |          0 |         0.936752 |          0.938561 |
| strogatz_barmag1  | ppo+random  |       5 |           0 |          0 |          0 |         0.936756 |          0.924761 |
| strogatz_barmag1  | rspg        |       5 |           0 |          0 |          0 |         0.913637 |          0.948038 |
| strogatz_barmag1  | rspg+elite  |       5 |           0 |          0 |          0 |         0.913637 |          0.939948 |
| strogatz_barmag1  | rspg+random |       5 |           0 |          0 |          0 |         0.934423 |          0.956172 |
| strogatz_barmag2  | bon         |       5 |           0 |          0 |          0 |         0.968821 |          0.976468 |
| strogatz_barmag2  | ppo         |       5 |           0 |          0 |          0 |         0.975218 |          0.975219 |
| strogatz_barmag2  | ppo+elite   |       5 |           0 |          0 |          0 |         0.983652 |          0.987664 |
| strogatz_barmag2  | ppo+random  |       5 |           0 |          0 |          0 |         0.965078 |          0.975219 |
| strogatz_barmag2  | rspg        |       5 |           0 |          0 |          0 |         0.984117 |          0.985048 |
| strogatz_barmag2  | rspg+elite  |       5 |           0 |          0 |          0 |         0.984062 |          0.985048 |
| strogatz_barmag2  | rspg+random |       5 |           0 |          0 |          0 |         0.983922 |          0.987156 |

## 2. Contrastes Pré-Registrados (Unidade = Problema, Seeds Pareadas)

| Hipótese | Família | Problemas | Δ Taxa | IC 95% (Bootstrap) | OR (MH) | p bruto | p Holm | Veredito |
|---|---|---:|---:|---|---:|---:|---:|---|
| `H1_ppo` | primary | 20 | +0.0400 | [-0.0100, +0.1100] | 5.00 | 0.4975 | 1.0000 | **inconclusive (not equivalence)** |
| `H1_rspg` | primary | 20 | -0.0300 | [-0.0900, +0.0200] | 0.81 | 0.5355 | 1.0000 | **inconclusive (not equivalence)** |
| `H2_interaction` | primary | 20 | -0.0700 | [-0.1900, +0.0100] | — | 0.3747 | 1.0000 | **inconclusive (not equivalence)** |
| `H3_vs_bon` | primary | 20 | +0.2500 | [+0.1000, +0.4200] | 126.00 | 0.0152 | 0.0915 | **inconclusive (not equivalence)** |
| `H4_ppo_mechanism` | primary | 20 | +0.1900 | [+0.0700, +0.3200] | 48.50 | 0.0162 | 0.0915 | **inconclusive (not equivalence)** |
| `H4_rspg_mechanism` | primary | 20 | -0.0100 | [-0.0400, +0.0200] | 0.93 | 1.0000 | 1.0000 | **inconclusive (not equivalence)** |

## 3. Teto de Expressividade dos Benchmarks

| Família | Total | Exata com C=1 | Exata com Fit (L-BFGS-B) | Fora do Vocabulário |
|---|---:|---:|---:|---:|
| nguyen | 12 | 12 | 0 | 0 |
| feynman | 121 | 79 | 41 | 1 |
| strogatz | 14 | 4 | 10 | 0 |
