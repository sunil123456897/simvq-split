# Calcite — Пост-трансформерная байтовая архитектура с `O(1)` памятью

Семейство бестокенизаторных байтовых моделей (`UTF-8`, `0.00%` разрывов многобайтовых символов) с постоянной по длине контекста памятью состояния (`O(1)` RAM), нативным `2-bit uint8 T-MAC LUT` инференсом и однофазным семантическим извлечением фактов (`Calcite v5 / v6-DensePtr v3`).

- **Ядро `Calcite v5` (`calcite_v5/`):** ортогонально-ассоциативный ствол `UnifiedHouseholderWoodburyLayer` (отражения Хаусхолдера `β ∈ [0, 2]`, stop-grad SPD-прецессия `P_t` в форме Жозефа) + `SurpriseGatedSemanticStore` (`Ring1024`, `100%` удержание чанков с детерминированным `O(1)` вытеснением и отвязанной логитовой калибровкой промаха). Обучается за **1 фазу** без стадийных байпасов.
- **Ядро `Calcite v4` (`calcite_v2/` + `kernels/`):** чанкер с предзамороженным UTF-8 роутером, `DeepCrossAttentionMix`, `ByteInductionCache` и нативные ядра `CUDA 13.5 / AVX-512F / Triton 3.6` (`2-bit uint8 T-MAC LUT`, `304.7 B/s` CPU / `625.3 B/s` GPU CUDA Graph).
- **Изоляция `Zero-Cheat`:** нейросетевые ядра (`calcite_v5/`, `calcite_v2/`, `simvq_split/`) работают строго над плотными тензорами и сырыми `token_ids` (`0` `re`/`ast`/символьных эвристик), а бейзлайны в `simvq_split/baselines.py` неприкосновенны (`0`-байтовый дифф к `HEAD`).

---

## Флагманские поколения (`VERIFIED`)

| Поколение | Масштаб / Веса | Ключевые метрики | Кэш состояния (`L = 32K`) | Отчёт |
| :--- | :--- | :--- | :--- | :--- |
| **`Calcite v5 / DensePtr v3`** (Фаза Q, 1 фаза) | `24.0M` FP (парный турнир) | `S_5 100%`, `Paraphrase Ndl@512/1500 81.25% / 75.0%`, `OV@1500 81.25% / 12.5%`, `Val 2.1472`, `stream <= 1.91e-5` | **`565.3 KB`** `O(1)` (`1,014x < RoPE_25M`) | [`Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md) |
| **`Calcite v4`** (Фаза P, `2-bit LUT`) | `26.26M` / `9.59 MiB` LUT | `Val LUT 1.9688`, `OW6 LUT 1.7135`, `L32K LUT 1.5946`, `N32K 31.25%`, `304.7 B/s` CPU / `625.3 B/s` GPU | **`631.5 KB`** `O(1)` (`908x < RoPE_25M`) | [`Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md) |
| **`Calcite-5 S3`** (Фаза K, Chinchilla `2-bit LUT`) | `85M` / `30.3 MiB` LUT | `Val FP/LUT 2.1093 / 2.1552`, `L2048 1.9347 / 1.9849`, `S_5 155.3% / 127.3%`, `SelF1 55.5% / 55.6%` | **`449.5 KB`** (`L = 2048`) | [`Phase_K_System1_Scaling_Report.md`](docs/reports/Phase_K_System1_Scaling_Report.md) |
| **`Calcite-6 / UEBR System-2`** (Фаза J, `0` BPTT) | Поверх `Tier-1 5.41 MB` LUT | `BlindDev 17.50%`, `Stress 12.69% (4.25x B0)`, `MultiArith-600 47.83%` | Константный граф операций | [`Phase_J_UEBR_System2_Report.md`](docs/reports/Phase_J_UEBR_System2_Report.md) |

---

## Структура репозитория

```text
.
├── calcite_v5/               # Активное ядро Calcite v5 / v6-DensePtr v3 (Фаза Q)
├── calcite_v2/               # Чистое ядро Calcite v2 / v3 / v3.1 / v4 (Фазы L–P)
├── simvq_split/              # Базовое ядро Calcite-5 v5 и неприкосновенный baselines.py
├── kernels/                  # Нативные CUDA/C++ ядра (2-bit T-MAC LUT, SWA, BIC, scans)
├── experiments/              # System-2 (uebr_system2, cram_gsm8k) и масштабирование (scaling_phase_k)
├── benchmarks/               # Датасеты (gsm8k, arc_agi, svamp, ood_math), phase_q_common.py и JSON-результаты
│   ├── phase_l_v2/           # Предзамороженный UTF-8 роутер и пробы Фазы L
│   ├── phase_m_v3/           # Метрики Фазы M
│   ├── phase_n_needle/       # Метрики Фазы N
│   ├── phase_o_p/            # Метрики Фаз O–P
│   └── phase_q_v5/           # Метрики Stage 0–3 Фазы Q (тяжёлые .pt и smoke_*.json в .gitignore)
├── checkpoints/              # 15 флагманских 2-bit LUT чекпоинтов + checkpoints/legacy/ (v12–v35)
├── docs/
│   ├── HISTORY.md            # Полная хроника и сводные таблицы Фаз A–N
│   ├── reports/              # 14 отчётов Фаз A–Q и архитектурный чертёж v5
│   └── legacy/               # Исторические отчёты v1–v28 (вкл. корпус v1_v21 для OW6)
├── scripts/                  # Утилиты (repo_guardrail.py, inspect_phase_q.py, muon_opt.py, colab_*.py)
│   ├── phase_q/              # Раннеры Stage 0–3 Фазы Q (единый --tier S1_5M|S2_25M турнир)
│   ├── phases_l_p/           # Раннеры завершённых Фаз L–P
│   └── validators/           # 9 автономных QA-валидаторов Фаз A–K
├── tests/                    # Zero-Cheat, CUDA/QAT, LUT, v3.1 и Calcite v5 тесты
├── research/                 # Исследовательские доклады и журналы фаз (01–15)
└── archive_v12_v36/          # Архив ранних прототипов v10.4–v36
```

---

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Полный локальный гардрейл (baselines 0-diff, ruff, anti-cheat, kernels, LUT, calcite_v5, карантин .md)
python -X utf8 -u scripts/repo_guardrail.py

# 2. Тесты активного ядра Calcite v5 (GPU + CPU)
python -m pytest tests/test_calcite_v5.py -q

# 3. Инспекция чекпоинтов и сводок Фазы Q без inline-скриптов
python -X utf8 -u scripts/inspect_phase_q.py json benchmarks/phase_q_v5/stage3_25m_v6_denseptr_v3_tournament.json
python -X utf8 -u scripts/inspect_phase_q.py ckpt benchmarks/phase_q_v5/stage3_25m_v5_cog.pt --probe

# 4. Smoke-прогон единого парного 1-фазного турнира Stage 3 (5M или 25M)
python -X utf8 -u scripts/phase_q/run_phase_q_stage3_tournament.py --tier S1_5M --track lm --smoke --summary

# 5. QA-валидатор Фазы K на CPU
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -u scripts/validators/validate_phase_k_results.py
```

---

## Документация

- **Актуальные отчёты:** [`docs/reports/Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md), [`docs/reports/Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md), [`docs/reports/Post_Transformer_Architecture_v5_Blueprint.md`](docs/reports/Post_Transformer_Architecture_v5_Blueprint.md).
- **Хроника Фаз A–N и все ранние таблицы:** [`docs/HISTORY.md`](docs/HISTORY.md) и каталог [`docs/reports/`](docs/reports/).
- **Инженерные контракты и ревью:** [`AGENTS.md`](AGENTS.md) и [`CODING_STANDARDS.md`](CODING_STANDARDS.md).
