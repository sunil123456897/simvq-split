# AGENTS.md — `Новая нейронка` (`Calcite v7` & `Calcite v5/v6`)

## Active Context Pointers
- **Активное ядро `Calcite v7-Minimal` (Фаза R / R+):** [`calcite_v7/`](calcite_v7/) (`model.py`, `delta_product.py`, `dp_triton.py`, `spacebyte_chunker.py`, `hnet_chunker.py`, `recurrent.py`, `episodic_attn.py`, `dense_ptr.py`, `quant_qat.py`, `stream_engine.py`), тесты [`tests/test_calcite_v7.py`](tests/test_calcite_v7.py), раннеры [`scripts/phase_r/`](scripts/phase_r/) и отчёт [`Phase_R_Calcite_v7_Report.md`](docs/reports/Phase_R_Calcite_v7_Report.md) (`5M / 25M / 85M`, `CrispSB_PureDP_R512`, `QuEST 2-bit LUT`).
- **Архитектурный чертёж:** [`Post_Transformer_Architecture_v5_Blueprint.md`](docs/reports/Post_Transformer_Architecture_v5_Blueprint.md) — концепция и узлы 1–4; синтез Фазы R — [`16_calcite_v7_deep_research_blueprint.md`](research/post_transformer_synthesis/16_calcite_v7_deep_research_blueprint.md).
- **Стандарты ревью диффов (`work-auditor`):** [`CODING_STANDARDS.md`](CODING_STANDARDS.md) — неформализуемые критерии честности и архитектуры по поколениям (`simvq_split/`, `calcite_v2/`, `calcite_v5/`, `calcite_v7/`, `kernels/`).
- **Общие фасады и CLI-инспектор (Фазы Q–R):**
  - [`benchmarks/phase_q_common.py`](benchmarks/phase_q_common.py) — единый импорт корпусов, эвалов и чекпоинтов `save_v5_checkpoint` / `load_v5_checkpoint`.
  - [`scripts/inspect_phase_q.py`](scripts/inspect_phase_q.py) — read-only осмотр `.pt` (`--probe` через `StoreForwardDiagnostics`) и сводок `.json` без inline-скриптов.
  - [`scripts/experiment_velocity.py`](scripts/experiment_velocity.py) — `WSDLRSchedule` и плато-ветвление для `Skaling L-shape + WSD`.
- **Замороженные поколения (`0`-байтный дифф в Фазе R+):**
  - [`calcite_v5/`](calcite_v5/) и [`scripts/phase_q/`](scripts/phase_q/) — зафиксированная база `Calcite v5 / v6-DensePtr v3` (отчёт [`Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md)).
  - [`simvq_split/`](simvq_split/) — ядро v5 (`baselines.py` неприкосновенен с `0`-байтным диффом к `HEAD`).
  - [`calcite_v2/`](calcite_v2/) — чистое ядро Фаз L–P (`Calcite v2..v4`, отчёт [`Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md)).
  - [`kernels/`](kernels/) — нативные CUDA/C++ ядра `2-bit LUT` T-MAC (`fast_packed_lut.py`) и сканы v3.1 (`fast_calcite_scans.py`, `fast_calcite_swa_chunker.py`, `fast_calcite_bic.py`).
  - [`experiments/`](experiments/) — `System-2` без BPTT (`uebr_system2/`, `cram_gsm8k/`) и контур масштабирования Фазы K (`scaling_phase_k/`).
- **Ранбук и архив Фаз A–P:** открывай [`calcite-phase-runner/SKILL.md`](.agents/skills/calcite-phase-runner/SKILL.md) при запуске фаз/гейтов и [`references/phase-archive.md`](.agents/skills/calcite-phase-runner/references/phase-archive.md) при работе с отчётами, инвариантами и чекпоинтами замороженных Фаз `A–P` и `v10.4`.

## Active Core Invariants
1. **Изоляция чистого нейросетевого ядра:** модули внутри `simvq_split/`, `calcite_v5/` и `calcite_v7/` оперируют строго плотными тензорами и сырыми `token_ids` (`0` `re`/`ast`/символьной логики; `simvq_split/baselines.py` неизменен относительно `HEAD`). В работе над Фазой R+ все `6` замороженных директорий (`simvq_split/`, `calcite_v2/`, `experiments/`, `kernels/`, `calcite_v5/`, `scripts/phase_q/`) держат `0`-байтный дифф.
2. **Методика масштабирования (`Skaling L-shape + WSD`, вместо полной сетки Chinchilla):**
   - Для оценки масштабирования по `(N, D)` и асимптотики `E_irred` используй связанный неаддитивный закон **`Skaling`** ($L(N, D) = (A N^{-\alpha} + B D^{-\beta})^k + E$, `arXiv:2608.07222v1`, на `Calcite v2` в `1.48x` точнее аддитивной Чинчиллы `k = 1` по MAPE) на **Г-образной сетке (`L-shape`)**: длинная `D`-полоса на дешёвом `S1_5M` + короткая `N`-полоса (`2` общих среза `D1, D2`) на `S2_25M` и `S3_85M` с монотонным переносом `LR/WD`.
   - Каждую точку `d_curve` снимай честным хвостом спада через **`WSD` плато-ветвление** (`scripts/experiment_velocity.py`) от единого плато (снапшот `model`/`opt` строго на CPU, после восстановления `MuonAdamWHybrid` явно вызывать `wsd.apply(opt, step)`), а фит проверяй мульти-стартом и out-of-sample (leave-one-corner-out).
3. **Инварианты `Calcite v7-Minimal` (`CrispSB_PureDP_R512`) и `QuEST 2-bit LUT` (`calcite_v7/`):**
   - **3 примитива без внимания и роутера:** `CrispSpaceByte` (`crisp_win8=True`, 0 encoder SSM + 1 decoder SSM, 4-строчная UTF-8 маска с `0.00%` разрывов) + `PureDP(n_h=4) + KDA + BlockAttnRes` + компактный `DensePtr Ring512 (d_lex=24)` с `O(1)` RAM (`183.8 KB` на `5M`, `282.6 KB` на `25M`, `496.3 KB` на `85M`) и `FP64` паритетом `< 1e-10`.
   - **Однофазный `QuEST 2-bit LUT` (`calcite_v7/quant_qat.py`):** `quest_ternary_ste` обязан выполнять точный `float16` round-trip шкалы (`scale_1d.to(torch.float16).float()`) для паритета с физическим `PackedLUT2BitLinear` (`< 2e-5`, `argmax = 100%`) и строго защищать в FP16/BF16 `lm_head`, `semantic_store.*`, `attnres_*`, `mor_routers.*`, `beta_proj` и все проекции с `min(shape) < 32`.
4. **Закон одного прогона и `DensePtr v3` (`calcite_v5/` / `calcite_v7/`):**
   - **Однофазное обучение:** 1 стадия от случайной инициализации, 1 оптимизатор (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`, `protect_crystal=False`), 1 лосс (`CE + 1.0 * get_sparsity_loss()`) без скрытых `set_*_active(False)` расписаний.
   - **Архитектура памяти (`Ring512/1024`):** `SurpriseGatedSemanticStore` сохраняет `100%` валидных чанков с детерминированным Surprise-Gated `O(1)` вытеснением, держит `min(shape) < 32` на всех обучаемых параметрах хранилища (`100%` AdamW, `0` в Muon) и изолирует LM-ствол (`h.detach()`, `dec_pre.detach()`, `h_byte.detach()`, `mem_res = 0.0`).
   - **Отвязанная логитовая калибровка промаха (`compute_miss_logits`):** расчёт `Delta_miss` идёт строго в пространстве логитов внутри `fuse_logits` по `g_copy.detach() * (1 - c_hit.detach())^2` с `8 * tanh(./8)`, маской `g_copy *= has_vis` (`0` расхождение при `n_vis == 0`) и ненулевой инициализацией `miss_fc2.weight` (`std=1e-3`, живые градиенты на шаге 0). Для диагностики используй `model(xb, return_store_diag=True)` (`StoreForwardDiagnostics`).
5. **Честность турниров и масштаб `25M–85M`:** эталонный `32K` KV-кэш `RoPE` вычисляется динамически через `compute_rope_cache_kb(cfg_rope, 32768)` для активного `tier` (`573,440 KB` на `25M`, `1,179,648 KB` на `85M`); на `RTX 5060 8 GB` прогоны идут с `micro_bs = 16` (`25M`) / `micro_bs = 8` (`85M`, `B=64`), атомарной записью JSON и проверкой `step1_digest`/`last_digest`. В кросс-тировых замерах `eval_val_memmap_bpb` и `eval_length_extrapolation_bpb` держи произведение `n_batches * eval_bs` строго постоянным (`384` и `32` seqs), иначе смена `eval_bs` вносит `+0.088..+0.165 BPB` смещения среза.
6. **Инварианты замороженных фаз (`BF16`, Woodbury `SPD`, `PackedLUT`, `AdamW(fused=True)`, `inference_mode(False)`, Phase K–P):** зафиксированы в [`references/phase-archive.md`](.agents/skills/calcite-phase-runner/references/phase-archive.md) и проверяются в `.git/hooks/pre-commit`.

## Core Verification Commands
- **Пре-коммит и CI-гардрейл:** `python -X utf8 -u scripts/repo_guardrail.py` (`baselines.py` `0`-дифф, `ruff` + `calcite_v5` `F401/F841`, `anti_cheat >= 17`, `fast_kernels >= 5`, `lut_v31 >= 13`, `calcite_v5 >= 29`, `staged_size <= 50 MiB`, `AGENTS.md <= 24 KB`, лексический карантин отчётов).
- **Ядро `Calcite v7` (`GPU + CPU`):** `python -m pytest tests/test_calcite_v7.py -q`.
- **Ядро `Calcite v5` (`GPU + CPU`):** `python -m pytest tests/test_calcite_v5.py -q`.
- **Полный пакет `Zero-Cheat` + v3 CUDA/QAT (`Фазы A–K`):**
  `python -m pytest tests/test_anti_cheat.py tests/test_cram_phase_c.py tests/test_cram_phase_f.py tests/test_phase_g_lut_and_scale.py tests/test_phase_h_qat_closure.py tests/test_phase_i_uebr_tracer.py tests/test_phase_j_uebr_system2.py tests/test_phase_k_scaling_law.py tests/test_fast_calcite_scans.py -q`
- **Инспекция чекпоинтов и JSON без inline-кода:**
  `python -X utf8 -u scripts/inspect_phase_q.py ckpt benchmarks/phase_q_v5/stage3_25m_v5_cog.pt --probe`
  `python -X utf8 -u scripts/inspect_phase_q.py json benchmarks/phase_q_v5/stage3_25m_v6_denseptr_v3_tournament.json`
- **Валидатор Фазы K:** `$env:CUDA_VISIBLE_DEVICES="-1"; python -X utf8 -u scripts/validators/validate_phase_k_results.py`.

## Remaining Phases & Speedup Roadmap (`Phase S-Train / R-4 → U`)
- **Фаза S-Train — Ускорение обучения `3–5×` при `0` потере качества (высший рычаг до `R-4` и `T`):**
  - Живой профиль `S2_25M` (`B=64, mbs=16, L=512`, `RTX 5060 8 GB`): `6× SwiGLU MLP = 9.5 ms`, `adamw.step = 1.1 ms`, `muon.step = 20.0 ms`, `6× DeltaProduct (Triton) = 56.5 ms`, но `_spacebyte_enforce_max_span_jit` жжёт `141–382 ms` (`46%` forward), `clip_grad_norm_` — `40.2 ms`, `BlockAttnRes` — `27.2 ms`, `chunker.dec_pre` — `23.3 ms`, а выключение `semantic_store` ускоряет шаг в `1.70×` (`812 → 479 ms`).
  - Конкретные правки: (1) заменить `_spacebyte_enforce_max_span_jit` на 1 Triton-ядро (`< 0.05 ms`), (2) убрать 4 `.item()` sync-столла из `encode_to_chunks`, (3) заменить `clip_grad_norm_` на `_foreach_norm` (`< 1 ms`), (4) сфузить `BlockAttnRes` и `dec_pre` SSM, (5) для длинного претрейна включать `.detach()`-изолированный `DensePtrV5Store` на хвосте `WSD` (`1.70×` быстрее + `mbs=32` без изменения градиентов ствола).
- **Фаза R-4 — Дожим `ParaphrasedNeedle` / `OV` / `Zero-Shot ICL` на `S2_25M`:**
  - Развести `Precision–Recall` конфликт `g_miss` vs `c_hit` на `d=448` (`v7_R3_25M`: `Trap = 81.2–87.5%`, `S_5 k16 = 61.3%`, `Val = 1.9039`, `OW6 = 2.2402`, но `Needle@1500 = 37.5%` против `v6_25M 75.0%` при `Trap = 56.2%`): проверить калибровку отказа без внимания или гибрид `CrispSpaceByte + 4 DP + 2 LocalSWA(8)` (`0` роутеров).
  - Подтянуть 4-shot `ICL` (`22.3%` против `RoPE 36.2%`) без `OW6`-переобучения (`lag=8` ломает `OW6` на `+0.20 BPB`).
- **Фаза S-Infer — Боевой стриминг и `2-bit LUT` рантайм:** убрать Python-dispatch оверхед `CalciteV7StreamEngine.step()` (`~120–138 B/s` → тысячи `B/s`) через CUDA Graphs / fused Triton/C++ `step()` и нативные 2-bit LUT ядра под `PackedLUT2BitLinear` (`8.05 MB` на `25M`).
- **Фаза T — Полноразмерный претрейн (`20–80 B/param`), `SFT` и внешние бенчмарки:**
  - Локальный `data_cache/train_utf8.u16.bin = 641.9 MB` (`641,881,325` байт) закрывает `S2_25M` до `1–3` эпох (`482 MB..1.93 GB`); для `S3_85M` (`1.71–6.83 GB`) нужен расширенный датасет.
  - Алгоритмическое ускорение претрейна (`2–4×` поверх `S-Train`): surprise/excess-loss отбор сложных чанков (`u_t` / `Rho-1` с `S1_5M` как reference scorer), progressive length `L=256 → 512 → 2048` (без RoPE) и рост `5M → 25M`, затем `SFT` и `ARC / HellaSwag / GSM8K / HumanEval`.
- **Фаза U — Энергетический `System-2` без BPTT поверх `Calcite v7`:** перенести проверенный в `experiments/` контур `CRAM+z / UEBR` (`Besag PL`, `0` шагов BPTT, в `40,058×` быстрее `BPTT` на графе ограничений) поверх обученной `Calcite v7-Minimal`.

