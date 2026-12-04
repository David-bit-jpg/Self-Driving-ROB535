| Setting | seeds | night mask AP | night box AP | day mask AP | pseudo labels | precision | recall |
|---|---|---|---|---|---|---|---|
| Stage 1, RGB only | 3 | 9.7 ± 0.3 | 13.6 ± 0.7 | 33.3 ± 0.1 |  |  |  |
| + IR silhouette head | 1 | 9.3 | 13.2 | 33.3 |  |  |  |
| + night relighting (no IR) | 3 | 10.6 ± 0.3 | 16.9 ± 0.5 | 33.6 ± 0.3 |  |  |  |
| + relighting + IR cut-out paste | 1 | 9.2 | 14.0 | 33.3 |  |  |  |
| + silhouette head + paste | 1 | 9.1 | 15.2 | 32.9 |  |  |  |
| Stage 1 full (+ thermal-prior mask head) | 3 | 9.1 ± 0.3 | 13.8 ± 0.8 | 33.1 ± 0.3 |  |  |  |
| Stage 2 student, labels from RGB stage 1 | 3 | 10.7 ± 0.4 | 13.9 ± 0.5 | 34.0 ± 0.4 | 209 | 0.71 | 0.14 |
| Stage 2 student, labels from full stage 1 | 3 | 11.0 ± 0.5 | 14.7 ± 0.5 | 33.8 ± 0.7 | 230 | 0.62 | 0.13 |
| Stage 2 student, + thermal check + soft masks | 3 | 8.4 ± 0.0 | 10.6 ± 0.1 | 33.4 ± 0.2 | 151 | 0.57 | 0.08 |
| Stage 2 student, score >= 0.3 (control) | 2 | 10.8 ± 0.3 | 14.4 ± 0.8 | 33.8 ± 0.5 | 368 | 0.45 | 0.15 |
| Stage 2 student, + thermal rescue 0.3-0.7 | 3 | 11.1 ± 0.3 | 15.2 ± 0.6 | 34.2 ± 0.1 | 253 | 0.57 | 0.13 |
| Stage 1, gain normalization | 1 | 8.3 | 13.0 | 32.4 |  |  |  |
| Voting control: 1 teacher, score >= 0.5, relit student | 3 | 12.3 ± 0.3 | 17.6 ± 0.5 | 33.6 ± 0.6 | 366 | 0.59 | 0.19 |
| Vote of RGB teachers (3 seeds x mirror) | 3 | 11.8 ± 0.3 | 16.9 ± 0.3 | 33.5 ± 0.2 | 330 | 0.65 | 0.19 |
| Vote of IR-taught teachers (3 seeds x mirror) | 3 | 10.7 ± 0.2 | 14.3 ± 0.3 | 33.8 ± 0.5 | 236 | 0.65 | 0.14 |
| Vote of both groups (12 voters) | 3 | 11.6 ± 0.2 | 16.1 ± 0.3 | 34.0 ± 0.6 | 265 | 0.71 | 0.17 |
| Both groups + agreement check | 3 | 11.3 ± 0.2 | 15.8 ± 0.6 | 33.9 ± 0.4 | 201 | 0.73 | 0.13 |
| Control: relit teacher, score >= 0.7 | 3 | 11.9 ± 0.1 | 17.1 ± 0.0 | 33.4 ± 0.5 | 315 | 0.64 | 0.18 |
| Relit teacher, 0.5, plain student (best, no night IR) | 3 | 12.4 ± 0.3 | 17.8 ± 0.3 | 33.6 ± 0.4 | 366 | 0.59 | 0.19 |
| Stage 1 + IR feature distillation (whole image) | 1 | 9.9 | 16.1 | 32.7 |  |  |  |
| Stage 1 + IR feature distillation (people weighted) | 1 | 9.7 | 15.7 | 32.7 |  |  |  |
| Stage 1 + IR distillation at labeled boxes | 1 | 10.4 | 15.8 | 32.6 |  |  |  |
| Stage 2 from IR-distilled teacher (whole image) | 1 | 11.2 | 15.0 | 33.1 | 347 | 0.58 | 0.18 |
| Stage 2 from IR-distilled teacher (people weighted) | 1 | 10.9 | 14.9 | 34.2 | 308 | 0.61 | 0.17 |
| Stage 2 from IR-distilled teacher (boxes) | 1 | 11.8 | 15.9 | 33.7 | 328 | 0.62 | 0.19 |
| B: IR teacher labels night IR, score >= 0.85 + ignore band, RGB student | 3 | 15.9 ± 0.1 | 24.3 ± 0.4 | 34.4 ± 0.1 | 943 | 0.86 | 0.74 |
| B: IR teacher labels night IR, score >= 0.85 (day-val F1 rule), RGB student | 3 | 15.7 ± 0.6 | 24.2 ± 0.8 | 34.2 ± 0.6 | 943 | 0.86 | 0.74 |
| Extension: score >= 0.5 + ignore band | 3 | 16.3 ± 0.2 | 24.1 ± 0.3 | 34.5 ± 0.7 | 1127 | 0.80 | 0.82 |
| Extension: second round (IR teacher retrained on its night labels) | 3 | 16.5 ± 0.5 | 24.2 ± 0.6 | 34.7 ± 0.4 | 1214 | 0.78 | 0.86 |
| Extension: pseudo labels weighted by teacher score | 3 | 16.4 ± 0.3 | 24.7 ± 0.4 | 34.8 ± 0.8 | 1127 | 0.80 | 0.82 |
| Extension: RGB+IR fusion teacher labels the night | 3 | 16.1 ± 0.3 | 24.8 ± 0.5 | 34.0 ± 0.2 | 947 | 0.83 | 0.72 |
| B (main): IR teacher labels night IR, score >= 0.5 (default cut), RGB student | 3 | 16.4 ± 0.2 | 24.4 ± 0.5 | 34.3 ± 0.7 | 1127 | 0.80 | 0.82 |
| B: IR labels + RGB teacher labels | 3 | 16.2 ± 0.2 | 24.1 ± 0.3 | 34.9 ± 0.4 | 1265 | 0.73 | 0.84 |
| B: IR labels + night-pair feature distillation | 3 | 16.4 ± 0.3 | 24.8 ± 0.7 | 34.3 ± 0.5 | 1127 | 0.80 | 0.82 |
| B: vote of 3 IR teachers x mirror | 3 | 16.1 ± 0.1 | 24.3 ± 0.3 | 34.3 ± 0.6 | 1070 | 0.85 | 0.82 |
| Upper bound: trained with night labels | 1 | 15.6 | 25.6 | 35.0 |  |  |  |

| Paired difference (same seed), night mask AP | seeds | mean | per seed |
|---|---|---|---|
| st_irlabel_band05 − st_irlabel | 3 | -0.12 | +0.1, -0.1, -0.3 |
| st_irlabel_r2 − st_irlabel | 3 | +0.05 | +0.0, +0.8, -0.7 |
| st_irlabel_w − st_irlabel | 3 | +0.02 | -0.0, -0.0, +0.1 |
| st_fuselabel − st_irlabel | 3 | -0.29 | -0.1, -0.4, -0.3 |
| st_irlabel_band − src_rgb | 3 | +6.29 | +6.3, +6.7, +5.9 |
| st_irlabel_band − st_single_plain | 3 | +3.57 | +3.3, +3.7, +3.7 |
| st_irlabel_band − st_irlabel_t85 | 3 | +0.28 | -0.3, +0.5, +0.7 |
| st_irlabel_band − st_irlabel | 3 | -0.48 | -0.4, -0.2, -0.9 |
| st_irlabel_t85 − src_rgb | 3 | +6.01 | +6.6, +6.2, +5.2 |
| st_irlabel_t85 − st_single_plain | 3 | +3.29 | +3.6, +3.2, +3.1 |
| st_irlabel_t85 − st_irlabel | 3 | -0.76 | -0.1, -0.6, -1.5 |
| st_irlabel − st_single_plain | 3 | +4.05 | +3.7, +3.9, +4.6 |
| st_irlabel − src_rgb | 3 | +6.77 | +6.7, +6.8, +6.7 |
| st_irunion − st_irlabel | 3 | -0.21 | -0.3, +0.2, -0.6 |
| st_irlabel_kd − st_irlabel | 3 | -0.08 | -0.2, +0.0, -0.0 |
| st_irvote − st_irlabel | 3 | -0.37 | -0.4, -0.3, -0.5 |
| st_single_plain − st_rgb | 3 | +1.65 | +1.7, +2.1, +1.1 |
| st_single − st_single_t7 | 3 | +0.45 | +0.5, +0.6, +0.2 |
| st_single_t7 − st_rgb | 3 | +1.16 | +1.0, +1.7, +0.8 |
| st_single_plain − st_single | 3 | +0.05 | +0.3, -0.3, +0.1 |
| src_irkd − src_relight | 1 | -0.68 | -0.7 |
| src_irkd_fg − src_relight | 1 | -0.90 | -0.9 |
| src_irkd_roi − src_relight | 1 | -0.20 | -0.2 |
| st_ens_both − st_rgb | 3 | +0.92 | +0.8, +1.2, +0.8 |
| st_ens_both − st_single | 3 | -0.68 | -0.6, -1.2, -0.2 |
| st_ens_agree − st_ens_both | 3 | -0.39 | -0.5, -0.3, -0.4 |
| st_ens_both − st_ens_rgb | 3 | -0.11 | +0.2, -0.2, -0.3 |
| st_full_rescue − st_full_low | 2 | +0.23 | -0.1, +0.6 |
| st_rgb − src_rgb | 3 | +1.07 | +1.3, +0.9, +1.0 |
| src_full − src_rgb | 3 | -0.54 | -0.4, -0.2, -1.1 |
| st_full − st_rgb | 3 | -2.28 | -2.5, -1.8, -2.5 |
| st_full − st_full_nocheck | 3 | -2.51 | -2.0, -3.1, -2.4 |
| st_full_nocheck − st_rgb | 3 | +0.23 | -0.4, +1.3, -0.2 |
