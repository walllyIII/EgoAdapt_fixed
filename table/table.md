# EgoAdapt — Results Tables

> **Legend:** **bold** = best, <u>underlined</u> = second best. Gray-shaded baseline rows in the paper are kept here as regular rows and marked *(baseline)*.

## Table 1 — Active speaker localization on EasyCom

Performance of active speaker localization on EasyCom. mAPs are in %, in the visual field of view. Most tests use 4-channel audio; EgoAdapt can dynamically choose the optimal number of channels.

| Method | mAP ↑ | GMACs ↓ | Params (M) ↓ | Energy (J) ↓ |
|---|---|---|---|---|
| MAVSL<sub>C+E</sub> *(baseline)* | 86.32 | 6.852 | 16.13 | 0.698 |
| LocoNet *(baseline)* | 71.83 | 3.364 | 34.30 | 1.104 |
| Sync-TalkNet *(baseline)* | 65.86 | 3.788 | 32.91 | 0.985 |
| ASD-Trans *(baseline)* | 70.13 | 3.621 | 15.03 | 0.482 |
| LW-ASD *(baseline)* | 71.60 | 1.280 | 5.36 | 0.145 |
| ListenToLook | 71.28 | 12.452 | 17.34 | 1.032 |
| AdaMML | 76.90 | 10.681 | 13.61 | 0.913 |
| VS-VIO | 72.31 | 7.873 | 5.97 | 0.266 |
| MUST | **89.88** | 0.642 | 2.17 | 0.029 |
| EgoAdapt w/o TeMPLe | 78.59 | 0.077 | 0.36 | 0.003 |
| **EgoAdapt** | <u>89.74</u> | **0.070** | **0.39** | **0.003** |
| Replication | 87.38 | 0.086 | 0.48 | 0.003 |

## Table 2 — Video action recognition

| Method | Input resolution ↓ | Verb ↑ | Noun ↑ | Action ↑ | GMACs ↓ |
|---|---|---|---|---|---|
| MoViNet-A6 *(baseline)* | 320 × 320 | 72.24 | 57.31 | 47.79 | 79.35 |
| TBN *(baseline)* | 224 × 224 | 66.03 | 47.24 | 36.72 | 75.73 |
| AdaFuse *(baseline)* | 224 × 224 | 65.52 | 55.75 | 50.16 | 95.84 |
| M&M *(baseline)* | 224 × 224 | 71.3 | 66.2 | 53.6 | 98.8 |
| LaViLa *(baseline)* | 224 × 224 | 72.0 | 62.9 | 51.0 | 185 |
| Ego-only *(baseline)* | 224 × 224 | 73.33 | 59.48 | 52.59 | 507.39 |
| ListenToLook | 224 × 224 | 61.27 | 52.52 | 39.85 | 380.46 |
| AdaMML | 224 × 224 | 64.95 | 55.27 | 41.73 | 277.76 |
| VS-VIO | 224 × 224 | 61.37 | 52.21 | 38.07 | 106.97 |
| TIM AV | 224 × 224 | **77.19** | **67.22** | **57.57** | 26.62 |
| EgoAdapt w/o TeMPLe | 224 × 224 | 68.34 | 59.02 | 50.88 | 5.79 |
| **EgoAdapt** | **224 × 224** | <u>76.65</u> | <u>66.83</u> | <u>56.74</u> | **7.14** |
| Replication w/o TeMPLe | 224 × 224 | 68.79 | 57.89 | 45.40 | 5.97 |
| Replication | 224 × 224 | 73.26 | 63.31 | 49.82 | 7.38 |

## Table 3 — Behavior anticipation on the AEA Dataset

Comparison of behavior anticipation **errors** (lower is better). Energy values (in J) are aggregated over three time windows (T₃₀₀ₘₛ, T₅₀₀ₘₛ, T₇₀₀ₘₛ).

| Method | Gaze T₃₀₀ | Gaze T₅₀₀ | Gaze T₇₀₀ | Orient. T₃₀₀ | Orient. T₅₀₀ | Orient. T₇₀₀ | Traj. T₃₀₀ | Traj. T₅₀₀ | Traj. T₇₀₀ | Energy (J) ↓ |
|---|---|---|---|---|---|---|---|---|---|---|
| MultitaskGP *(baseline)* | 11.42 | 15.59 | 18.40 | <u>4.70</u> | 9.28 | 12.27 | 13.75 | 17.86 | 20.02 | 0.056 |
| GazeMLE *(baseline)* | 10.74 | 14.37 | 18.14 | 4.68 | 9.11 | 12.03 | 14.33 | 16.02 | 18.64 | 1.371 |
| GLC *(baseline)* | 10.21 | 14.66 | 17.80 | 4.76 | 8.98 | 11.70 | 13.15 | 15.39 | 17.41 | 0.972 |
| ListenToLook | 13.68 | 17.24 | 19.02 | 5.47 | 8.92 | 11.36 | 13.54 | 15.11 | 17.02 | 0.512 |
| AdaMML | 12.16 | 16.70 | 18.31 | 5.41 | 8.76 | 11.24 | 13.27 | 14.10 | 16.28 | 0.296 |
| VS-VIO | 14.83 | 19.27 | 20.54 | 8.41 | 12.44 | 13.19 | 15.71 | 16.92 | 18.53 | 0.097 |
| MuST<sub>AVB</sub> | <u>9.17</u> | <u>12.15</u> | 14.75 | 4.78 | **7.36** | **9.90** | 9.96 | 12.38 | 13.95 | 0.029 |
| EgoAdapt w/o TeMPLe | 10.95 | 14.69 | 16.18 | 5.20 | 7.88 | 10.81 | 11.50 | 13.66 | 12.98 | 0.003 |
| **EgoAdapt** | **8.53** | **11.93** | **14.58** | **4.61** | <u>7.39</u> | <u>9.91</u> | **9.58** | **11.97** | **13.36** | **0.003** |
| Replication | 6.69 | 6.79 | 5.86 | 78.41 | 78.57 | 78.60 | 1.91 | 1.68 | 1.24 | 0.0015 |

## Table 4 — Ablation on modality usage (AR and ASL)

Performance and efficiency across modality usage on EgoAdapt. Values of λ_K are in the format [Visual, Audio, Behavior].

| λ_K | γ | AR Acc. ↑ | AR GMACs ↓ | ASL mAP ↑ | ASL GMACs ↓ |
|---|---|---|---|---|---|
| [0, 0, 0] | 0 | 56.99 | 13.68 | 89.77 | 0.391 |
| [1, 1, 1] | 1 | 56.27 | 9.23 | 89.48 | 0.102 |
| [1, 0.05, 0.03] | 1 | 56.83 | 7.67 | 89.76 | 0.092 |
| **[1, 0.05, 0.03]** | **10** | <u>56.74</u> | **7.14** | <u>89.75</u> | **0.070** |
