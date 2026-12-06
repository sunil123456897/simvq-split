# Calcite — Пост-трансформерная байтовая архитектура с `O(1)` памятью

Семейство бестокенизаторных байтовых моделей (`UTF-8`, `0.00%` разрывов многобайтовых символов) с постоянной по длине контекста памятью состояния (`O(1)` RAM), физическим `2-bit uint8 T-MAC LUT` инференсом и энергетическим контуром `System-2` без `BPTT`.

- **Активное ядро `Calcite v7-Minimal` (`calcite_v7/`, Фазы `R / S-Train / R-4 / S-Infer / T0 / T / U`):** 3 чистых тензорных примитива без слоёв внимания и без обучаемого роутера — `CrispSpaceByte` (4-строчная UTF-8 маска + чёткое окно `c_win8` + 1 декодерный SSM), `6× GatedDeltaProduct(n_h=4) + KDA + BlockAttnRes` и компактное хранилище `DensePtrV6Store Ring512` (`311.45 KB` `O(1)` кэш @ `32K`, в `1,841×` меньше `RoPE 25M`, `FP64` паритет стрим/форвард `<= 4.26e-14`).
- **Боевой стриминг и `2-bit LUT` рантайм (`Phase S-Infer`):** чекпоинт [`checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt`](checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt) (`8.09 MiB` футпринта, `53` слоя `PackedLUT2BitLinear`, паритет `1.14e-5`, `argmax = 100%`) работает через [`CalciteV7StreamEngine`](calcite_v7/stream_engine.py) (`2` статических CUDA-графа + Triton на GPU и однопоточное `AVX-512F` C++ расширение на CPU): `2,655–2,980 B/s` GPU, `1,038–1,212 B/s` CPU (`t1`) и `prefill 32K` за `326.9 ms`.
- **Замороженные поколения (`0`-байтный дифф в Фазах `R+`):** `Calcite v5 / v6-DensePtr v3` (`calcite_v5/`), `Calcite v2..v4` (`calcite_v2/`), нативные ядра (`kernels/`), базовый `Calcite-5` (`simvq_split/`, с неприкосновенным `baselines.py`) и контур `System-2` без `BPTT` (`experiments/uebr_system2/`, `experiments/cram_gsm8k/`).
- **Изоляция `Zero-Cheat`:** нейросетевые ядра (`calcite_v7/`, `calcite_v5/`, `calcite_v2/`, `simvq_split/`) работают строго над плотными тензорами и сырыми `token_ids` (`0` `re`/`ast`/символьных эвристик).

---

## Флагманские поколения (`VERIFIED`)

| Поколение | Масштаб / Веса | Ключевые метрики | Кэш состояния (`L = 32K`) | Отчёт |
| :--- | :--- | :--- | :--- | :--- |
| **`Calcite v7-Minimal S3_85M`** (Фаза `W`, `1.0` эп. `23.4 B/p`, `6` доменов) | `85.47M` `BF16` / **`27.45 MiB` `2-bit LUT`** (`32.17 MiB` `.pt`) | `ValMD384 1.3556` (`LUT 1.4201`), `OW6 1.5492` (`LUT 1.5806`), `L32K 1.2301`, `4-shot ICL 46.55%`, `LAMBADA 8.00%` (`PPL 1,462`), `PIQA 55.98%`, `HellaSwag 27.70%` (`LUT 27.90%`); `2,029 B/s` GPU / `667 B/s` CPU `AVX-512F` | **`525.21 KB`** `O(1)` (`2,246× < RoPE_85M`, `0` attention) | [`Phase_W_S3_85M_MultiDomain_Report.md`](docs/reports/Phase_W_S3_85M_MultiDomain_Report.md) |
| **`Calcite v7-Minimal S2_25M`** (Фазы `R–T`, `2.0` эп. `53.3 B/p`) | `24.08M` `BF16` / **`8.09 MiB` `2-bit LUT`** | `Val384 1.4013` (`LUT 1.5358`), `OW6 1.6776`, `L32K 1.1816`, `ARC-E 32.49%`, `PIQA 53.65%`, `LAMBADA 3.60%` (`PPL 6,944`); `2,655 B/s` GPU / `1,038 B/s` CPU `AVX-512F` | **`311.45 KB`** `O(1)` (`1,841× < RoPE_25M`, `0` attention) | [`Phase_T_Calcite_v7_Pretrain_Report.md`](docs/reports/Phase_T_Calcite_v7_Pretrain_Report.md) |
| **`Calcite v7 + UEBR / UEBR+ Dual-System`** (Фазы `U / U+`, `0` BPTT) | Поверх `8.09 MiB` `v7 LUT` | `GSM8K Test 13.57%` (`9.0×` к `Sys-1`), `BlindDev 18.72%`, `Stress 13.84%` (`BayesSoftUnion λ=1`, снят обвал `U1`), `MultiArith 47.67%`, `Calc-MAWPS 1/1` (`33.14%`, `unary 43.98%`); живой `--system2` CLI | `311.45 KB` + константный граф | [`Phase_U_Calcite_v7_System2_Report.md`](docs/reports/Phase_U_Calcite_v7_System2_Report.md), [`Phase_U_Plus_DualSystem_And_LUT_Report.md`](docs/reports/Phase_U_Plus_DualSystem_And_LUT_Report.md) |
| **`Calcite v5 / DensePtr v3`** (Фаза `Q`, 1 фаза) | `24.0M` FP (парный турнир) | `S_5 100%`, `Paraphrase Ndl@512/1500 81.25% / 75.0%`, `OV@1500 81.25% / 12.5%`, `Val 2.1472`, `stream <= 1.91e-5` | **`565.3 KB`** `O(1)` (`1,014× < RoPE_25M`) | [`Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md) |
| **`Calcite v4`** (Фаза `P`, `2-bit LUT`) | `26.26M` / `9.59 MiB` LUT | `Val LUT 1.9688`, `OW6 LUT 1.7135`, `L32K LUT 1.5946`, `N32K 31.25%`, `304.7 B/s` CPU / `625.3 B/s` GPU | **`631.5 KB`** `O(1)` (`908× < RoPE_25M`) | [`Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md) |
| **`Calcite-5 S3`** (Фаза `K`, Chinchilla `2-bit LUT`) | `85M` / `30.3 MiB` LUT | `Val FP/LUT 2.1093 / 2.1552`, `L2048 1.9347 / 1.9849`, `S_5 155.3% / 127.3%`, `SelF1 55.5% / 55.6%` | **`449.5 KB`** (`L = 2048`) | [`Phase_K_System1_Scaling_Report.md`](docs/reports/Phase_K_System1_Scaling_Report.md) |

---

## Структура репозитория

```text
.
├── calcite_v7/               # Активное ядро Calcite v7-Minimal (PureDP, CrispSpaceByte, DensePtrV6, Triton, AVX-512F, CUDA Graphs)
├── calcite_v5/               # Замороженное ядро Calcite v5 / v6-DensePtr v3 (Фаза Q)
├── calcite_v2/               # Замороженное ядро Calcite v2 / v3 / v3.1 / v4 (Фазы L–P)
├── simvq_split/              # Базовое ядро Calcite-5 v5 и неприкосновенный baselines.py
├── kernels/                  # Нативные CUDA/C++ ядра (2-bit T-MAC LUT, SWA, BIC, scans)
├── experiments/              # System-2 без BPTT (uebr_system2, cram_gsm8k) и масштабирование (scaling_phase_k)
├── benchmarks/               # Датасеты (gsm8k, arc_agi, svamp, ood_math), phase_q_common.py и JSON-результаты
│   ├── phase_r_v7/           # Метрики Фаз R / S-Train / R-4 / S-Infer / T0 / T / W2 (тяжёлые .pt в .gitignore)
│   ├── phase_u_v7/           # Метрики Фазы U (UEBR System-2 поверх Calcite v7 LUT)
│   ├── phase_q_v5/           # Метрики Stage 0–3 Фазы Q
│   └── phase_l_v2..o_p/      # Архивные метрики Фаз L–P
├── checkpoints/              # 17 флагманских 2-bit LUT чекпоинтов (вкл. calcite_v7_s2_25m_ep2_2bit_lut.pt и calcite_v7_s3_85m_md_2bit_lut.pt)
├── docs/
│   ├── HISTORY.md            # Полная хроника и сводные таблицы Фаз A–N
│   ├── reports/              # 19 отчётов Фаз A–W и архитектурный чертёж v5
│   └── legacy/               # Исторические отчёты v1–v28 (вкл. корпус v1_v21 для OW6)
├── scripts/                  # CLI и утилиты (infer_calcite_v7.py, repo_guardrail.py, inspect_phase_q.py, muon_opt.py, experiment_velocity.py)
│   ├── phase_r/              # Раннеры и бенчмарки Фаз R / S-Train / R-4 / S-Infer / T0 / T / W2
│   ├── scale_v7/             # Кластерный и многодоменный стек Фаз V–W (DDP, ZeRO-1 Muon, Sharded Stream, VRAM Checkpointing, S3_85M Arm0 KD)
│   ├── phase_u/              # Раннеры Фаз U / U+ (UEBR System-2)
│   ├── phase_q/              # Замороженные раннеры Фазы Q
│   ├── phases_l_p/           # Раннеры завершённых Фаз L–P
│   └── validators/           # 9 автономных QA-валидаторов Фаз A–K
├── tests/                    # Zero-Cheat, CUDA/QAT, LUT, v3.1, Calcite v5 и Calcite v7 / T0 / T / U / CLI тесты
├── research/                 # Исследовательские доклады и журналы фаз (01–16)
└── archive_v12_v36/          # Архив ранних прототипов v10.4–v36
```

---

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Осмотр и стриминг-инференс флагманского 8.09 MiB 2-bit LUT чекпоинта Calcite v7 (GPU CUDA Graphs, CPU AVX-512F и опциональный --system2 UEBR+)
python -X utf8 -u scripts/infer_calcite_v7.py --info
python -X utf8 -u scripts/infer_calcite_v7.py --prompt "The capital of France is" --max-new-bytes 64
python -X utf8 -u scripts/infer_calcite_v7.py --device cpu --prompt "Привет, мир!" --max-new-bytes 64
python -X utf8 -u scripts/infer_calcite_v7.py --system2 benchmarks/phase_u_v7/uebr_plus_v7_lut.pt --prompt "Dan found 56 seashells and gave 22 away. How many left?" --json

# 2. Полный локальный гардрейл (baselines 0-diff, ruff v5+v7, anti-cheat, kernels, LUT, calcite_v5, calcite_v7 + T0/T/U/CLI, карантин .md)
python -X utf8 -u scripts/repo_guardrail.py

# 3. Полный пакет юнит-тестов Calcite v7 (GPU + CPU)
python -m pytest tests/test_calcite_v7.py tests/test_infer_calcite_v7.py -q

# 4. Инспекция архивных чекпоинтов и сводок Фазы Q без inline-скриптов
python -X utf8 -u scripts/inspect_phase_q.py json benchmarks/phase_q_v5/stage3_25m_v6_denseptr_v3_tournament.json
```

---

## Документация

- **Отчёты `Calcite v7`:** [`docs/reports/Phase_V_Scale_Ready_Report.md`](docs/reports/Phase_V_Scale_Ready_Report.md), [`docs/reports/Phase_U_Plus_DualSystem_And_LUT_Report.md`](docs/reports/Phase_U_Plus_DualSystem_And_LUT_Report.md), [`docs/reports/Phase_U_Calcite_v7_System2_Report.md`](docs/reports/Phase_U_Calcite_v7_System2_Report.md), [`docs/reports/Phase_T_Calcite_v7_Pretrain_Report.md`](docs/reports/Phase_T_Calcite_v7_Pretrain_Report.md), [`docs/reports/Phase_R_Calcite_v7_Report.md`](docs/reports/Phase_R_Calcite_v7_Report.md).
- **Архивные поколения и чертёж:** [`docs/reports/Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md), [`docs/reports/Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md), [`docs/reports/Post_Transformer_Architecture_v5_Blueprint.md`](docs/reports/Post_Transformer_Architecture_v5_Blueprint.md), [`docs/HISTORY.md`](docs/HISTORY.md).
- **Инженерные контракты и ревью:** [`AGENTS.md`](AGENTS.md) и [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
