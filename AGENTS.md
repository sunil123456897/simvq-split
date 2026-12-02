# AGENTS.md — `Новая нейронка` (`Calcite v5` & `Calcite-5/6`)

## Active Context Pointers
- **Архитектурный чертёж:** [`Post_Transformer_Architecture_v5_Blueprint.md`](docs/reports/Post_Transformer_Architecture_v5_Blueprint.md) — концепция и узлы 1–4.
- **Стандарты ревью диффов (`work-auditor`):** [`CODING_STANDARDS.md`](CODING_STANDARDS.md) — неформализуемые критерии честности и архитектуры по поколениям (`simvq_split/`, `calcite_v2/`, `calcite_v5/`, `kernels/`).
- **Активное ядро `Calcite v5 / v6-DensePtr v3` (Фаза Q):** [`calcite_v5/`](calcite_v5/) (`model.py`, `unified_memory.py`, `uhw_triton.py`, `semantic_store.py`, `chunker.py`, `norm.py`, `stream_engine.py`, `tests/test_calcite_v5.py`). Открывай [`Phase_Q_Calcite_v5_Report.md`](docs/reports/Phase_Q_Calcite_v5_Report.md) при анализе метрик Stage 0–3 (`5M` и `25M`).
- **Общие фасады, CLI-инспектор и турнир Фазы Q:**
  - [`benchmarks/phase_q_common.py`](benchmarks/phase_q_common.py) — единый импорт корпусов, эвалов и чекпоинтов `save_v5_checkpoint` / `load_v5_checkpoint`.
  - [`scripts/inspect_phase_q.py`](scripts/inspect_phase_q.py) — read-only осмотр `.pt` (`--probe` через `StoreForwardDiagnostics`) и сводок `.json` без inline-скриптов.
  - [`scripts/phase_q/run_phase_q_stage3_tournament.py`](scripts/phase_q/run_phase_q_stage3_tournament.py) — единый `--tier S1_5M|S2_25M` парный 1-фазный турнир (совместимый алиас `scripts/phase_q/run_phase_q_stage3_25m.py`).
- **Замороженные поколения и системные модули:**
  - [`simvq_split/`](simvq_split/) — ядро v5 (`baselines.py` неприкосновенен с `0`-байтным диффом к `HEAD`).
  - [`calcite_v2/`](calcite_v2/) — чистое ядро Фаз L–P (`Calcite v2..v4`, отчёт [`Phase_P_Calcite_v4_Report.md`](docs/reports/Phase_P_Calcite_v4_Report.md)).
  - [`kernels/`](kernels/) — нативные CUDA/C++ ядра `2-bit LUT` T-MAC (`fast_packed_lut.py`) и сканы v3.1 (`fast_calcite_scans.py`, `fast_calcite_swa_chunker.py`, `fast_calcite_bic.py`).
  - [`experiments/`](experiments/) — `System-2` без BPTT (`uebr_system2/`, `cram_gsm8k/`) и контур масштабирования Фазы K (`scaling_phase_k/`).
- **Ранбук и архив Фаз A–P:** открывай [`calcite-phase-runner/SKILL.md`](.agents/skills/calcite-phase-runner/SKILL.md) при запуске фаз/гейтов и [`references/phase-archive.md`](.agents/skills/calcite-phase-runner/references/phase-archive.md) при работе с отчётами, инвариантами и чекпоинтами замороженных Фаз `A–P` и `v10.4`.

## Active Core Invariants
1. **Изоляция чистого нейросетевого ядра:** модули внутри `simvq_split/` и `calcite_v5/` оперируют строго плотными тензорами и сырыми `token_ids` (`0` `re`/`ast`/символьной логики; `simvq_split/baselines.py` неизменен относительно `HEAD`). В работе над Фазой Q+ директории `simvq_split/`, `experiments/`, `calcite_v2/`, `kernels/` остаются нетронутыми (`0`-байтный дифф).
2. **Закон одного прогона и `DensePtr v3` (`calcite_v5/`):**
   - **Однофазное обучение:** 1 стадия от случайной инициализации + предзамороженный UTF-8 роутер (`benchmarks/phase_l_v2/frozen_utf8_router.pt`), 1 оптимизатор (`MuonAdamWHybrid`, `woodbury_lr_mult=1.0`, `protect_crystal=False`) и 1 лосс (`CE + 1.0 * get_sparsity_loss()`) без скрытых `set_*_active(False)` расписаний.
   - **Архитектура памяти (`Ring1024`):** `SurpriseGatedSemanticStore` сохраняет `100%` валидных чанков с детерминированным Surprise-Gated `O(1)` вытеснением (`max_entries=1024`), держит `min(shape) < 32` на всех обучаемых параметрах хранилища (`100%` AdamW, `0` в Muon) и изолирует LM-ствол (`h.detach()`, `dec_pre.detach()`, `h_byte.detach()`, `mem_res = 0.0`).
   - **Отвязанная логитовая калибровка промаха (`compute_miss_logits`):** расчёт `Delta_miss` идёт строго в пространстве логитов внутри `fuse_logits` по `g_copy.detach() * (1 - c_hit.detach())^2` с `8 * tanh(./8)`, маской `g_copy *= has_vis` (`0` расхождение при `n_vis == 0`) и ненулевой инициализацией `miss_fc2.weight` (`std=1e-3`, живые градиенты на шаге 0). Для диагностики используй `model(xb, return_store_diag=True)` (`StoreForwardDiagnostics`).
3. **Честность турниров и масштаб `25M+`:** эталонный `32K` KV-кэш `RoPE` вычисляется динамически через `compute_rope_cache_kb(cfg_rope, 32768)` для активного `tier` (`573,440 KB` на `25M`); на `RTX 5060 8 GB` прогон `25M` идёт с `micro_bs = 16` (`B=64`), атомарной записью JSON и проверкой `step1_digest`/`last_digest`.
4. **Инварианты замороженных фаз (`BF16`, Woodbury `SPD`, `PackedLUT`, `AdamW(fused=True)`, `inference_mode(False)`, Phase K–P):** зафиксированы в [`references/phase-archive.md`](.agents/skills/calcite-phase-runner/references/phase-archive.md) и проверяются в `.git/hooks/pre-commit`.

## Core Verification Commands
- **Пре-коммит и CI-гардрейл:** `python -X utf8 -u scripts/repo_guardrail.py` (`baselines.py` `0`-дифф, `ruff` + `calcite_v5` `F401/F841`, `anti_cheat >= 17`, `fast_kernels >= 5`, `lut_v31 >= 13`, `calcite_v5 >= 29`, `staged_size <= 50 MiB`, `AGENTS.md <= 24 KB`, лексический карантин отчётов).
- **Ядро `Calcite v5` (`GPU + CPU`):** `python -m pytest tests/test_calcite_v5.py -q`.
- **Полный пакет `Zero-Cheat` + v3 CUDA/QAT (`Фазы A–K`):**
  `python -m pytest tests/test_anti_cheat.py tests/test_cram_phase_c.py tests/test_cram_phase_f.py tests/test_phase_g_lut_and_scale.py tests/test_phase_h_qat_closure.py tests/test_phase_i_uebr_tracer.py tests/test_phase_j_uebr_system2.py tests/test_phase_k_scaling_law.py tests/test_fast_calcite_scans.py -q`
- **Инспекция чекпоинтов и JSON без inline-кода:**
  `python -X utf8 -u scripts/inspect_phase_q.py ckpt benchmarks/phase_q_v5/stage3_25m_v5_cog.pt --probe`
  `python -X utf8 -u scripts/inspect_phase_q.py json benchmarks/phase_q_v5/stage3_25m_v6_denseptr_v3_tournament.json`
- **Валидатор Фазы K:** `$env:CUDA_VISIBLE_DEVICES="-1"; python -X utf8 -u scripts/validators/validate_phase_k_results.py`.
