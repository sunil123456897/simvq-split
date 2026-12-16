# Реестр идей и история эволюции Calcite (`docs/IDEAS_LEDGER.md`)

Сводная карта всех архитектурных, тренировочных и системных идей, проверенных в проекте от первых прототипов `v1..v36` до `Calcite v7-Minimal` и `Calcite-X` (Фаза `X6`).

**Восстановление любого удалённого модуля или эксперимента из истории:**
Весь пред-очисточный снимок репозитория (`225,501` строк Python, `7` поколений, `40` чекпоинтов, коммит `f8f8257`) навечно зафиксирован в git-теге **`archive/pre-cleanup-v7-x6`**:
```bash
git show archive/pre-cleanup-v7-x6:<path/to/file.py>
git checkout archive/pre-cleanup-v7-x6 -- <path/to/dir>
```
Все 25 исторических отчётов (`docs/reports/`), исследовательские заметки (`research/`), хроника Фаз A-N (`docs/HISTORY.md`) и JSON-протоколы замеров (`benchmarks/`) сохранены прямо в рабочей ветке.

---

## 1. Выжившие решения (активное ядро `calcite/`)

| Идея / Узел | Фаза | Проверенный эффект | Где живёт сейчас |
| :--- | :--- | :--- | :--- |
| **`CrispSpaceByte` (`0` encoder SSM + `1` decoder SSM + 4-строчная UTF-8 маска)** | `R (4C->4D)` | `0.00%` разрывов многобайтового UTF-8; удаление энкодерного SSM подняло `S_5 k=2/8` с `12.7/3.3%` до `100.0/89.3%`; скалярный FSM на CPU позволил зашить декодирование в 1 CUDA Graph | [`calcite/chunker.py`](../calcite/chunker.py), [`calcite/kernels/fast_stream.py`](../calcite/kernels/fast_stream.py) |
| **`GatedDeltaProduct(n_h=4) + KDA` + `BlockAttnRes` (`0` attention, `0` RoPE)** | `R (P1, P3, P4B)` | `-50%` RAM линейных матриц против `UHW` (удалены `P_t`, форма Жозефа и Kalman); рывок `S_5 k=16` (`3.3% -> 49.3%` на `5M`, `7.3% -> 51.3%` на `25M`); `S3_85M` `525.21 KB` @ `32K` (`2,246x < RoPE_85M`) | [`calcite/delta_product.py`](../calcite/delta_product.py), [`calcite/model.py`](../calcite/model.py) |
| **`DensePtrV6Store` (`Ring512`, `.detach()` + `min(shape) < 32`)** | `Q, R-3, R-4, W` | Каузальный выигрыш на полном `HellaSwag (n=1000)`: `+2.60 п.п.` (`p=0.0103`, `85M LUT`) и `+3.50 п.п.` (`p=0.00056`, `Calcite-X LUT`); `100%` AdamW и автоматическая защита в FP16 | [`calcite/dense_ptr.py`](../calcite/dense_ptr.py) |
| **`ByteChunkEngram` + `INT8` Host-RAM offload (`Calcite-X`)** | `X1-X4` | Вынос `34.6M` разреженных N-грамм/чанк-таблиц в CPU Host RAM (`35.77 MiB` INT8, `0.0 MB` GPU VRAM) поверх `8.68 MiB` `2-bit LUT` ствола (`24.4M` активных): догнал `S3_85M` по `LAMBADA` (`8.4%`) при `3.5x` меньшем активном стволе | [`calcite/engram.py`](../calcite/engram.py), [`calcite/quant.py`](../calcite/quant.py) |
| **Физический `2-bit uint8` base-3 `T-MAC LUT` + `QuEST` (`scale_fp16` round-trip) + `Arm0` KD** | `A, G, R5, V, W` | Сжатие матриц `16.0x` (`S2_25M`: `8.09 MiB`, `S3_85M`: `32.17 MiB`), паритет `<= 1.14e-5`, `argmax = 100%`; `bf16_plus_post_quant` (`AdamW KD lr -> 1e-5`) стабильно побил 1-фазный QAT и hidden-loss дистилляцию | [`calcite/quant.py`](../calcite/quant.py), [`calcite/kernels/fast_packed_lut.py`](../calcite/kernels/fast_packed_lut.py), [`scripts/quantize.py`](../scripts/quantize.py) |
| **Стек ускорения `S-Train` + `S-Infer` (Triton `custom_op`, 2 CUDA Graphs, CPU `AVX-512F`)** | `S-Train, S-Infer` | Обучение `2.3x-2.9x` (`|dVal| = 0.0036 BPB`); инференс на `S2_25M LUT`: `2,655-2,980 B/s` GPU и `1,038-1,212 B/s` CPU (`t1`); на `S3_85M LUT`: `2,029 B/s` GPU и `667 B/s` CPU (`4.61x` к BF16) | [`calcite/kernels/`](../calcite/kernels) |
| **Кластерный претрейн (`MuonAdamWHybrid polar4`, `G-Stack L/2->L`, `WSD`, `O(1)` Feistel `ShardedByteStream`, ZeRO-1 DDP)** | `T0, T, V, W` | `G-Stack` ускоряет претрейн в `1.25x-1.52x` (`jump_ce <= +0.045`); Feistel-стрим держит `O(1)` RAM с точным `--resume`; селективный checkpointing укладывает `S3_85M` в `4.27 GB` VRAM (Windows WDDM cap `5.5 GB`) | [`calcite/optim.py`](../calcite/optim.py), [`calcite/training.py`](../calcite/training.py), [`scripts/train.py`](../scripts/train.py) |

---

## 2. Фальсифицированные, устаревшие и отклонённые идеи (в `archive/pre-cleanup-v7-x6`)

| Идея | Фазы | Что случилось и почему отклонено | Где лежит в архиве (`archive/pre-cleanup-v7-x6`) | Отчёт в `docs/reports/` |
| :--- | :--- | :--- | :--- | :--- |
| **`VoronoiCrystalLayer` (перестановки Биркгофа) + `NeuralWoodburyLayer` (`P_t`, форма Жозефа, Kalman `UHW`)** | `A-Q` | Заменены на один тензор состояния `S_t` в `GatedDeltaProduct(n_h=4)`: `-50%` RAM матриц и кратный рост `S_5 k=16` без нестабильности `Cholesky`/`eigvalsh` | `simvq_split/`, `calcite_v2/`, `calcite_v5/`, `kernels/fast_calcite_scans.py` | [`Phase_Q_Calcite_v5_Report.md`](reports/Phase_Q_Calcite_v5_Report.md), [`Phase_R_Calcite_v7_Report.md`](reports/Phase_R_Calcite_v7_Report.md) |
| **Обучаемые байтовые роутеры (`SurpriseHNetChunker`, `frozen_utf8_router.pt`, `HNetByteChunker`) + `Byte-SWA(24)`** | `B, L-Q, R4` | Проиграли 4-строчной маске `CrispSpaceByte` по скорости, простоте и `S_5` (`10-13%` vs `100%` из-за размытия в энкодерном SSM) | `calcite_v5/chunker.py`, `calcite_v7/hnet_chunker.py` | [`Phase_R_Calcite_v7_Report.md`](reports/Phase_R_Calcite_v7_Report.md) |
| **`ByteInductionCache` (`k=4` + `k=7` байтовый кэш копирования)** | `N-P` | Давал verbatim `Needle`, но ломался на парафразах; заменён на `DensePtrV6Store` | `calcite_v2/`, `kernels/fast_calcite_bic.py` | [`Phase_N_Calcite_v31_Report.md`](reports/Phase_N_Calcite_v31_Report.md), [`Phase_P_Calcite_v4_Report.md`](reports/Phase_P_Calcite_v4_Report.md) |
| **`3:1 BEA` (Bounded Episodic Attention) + `Middle-Cycle MoR (T=3)` + `LoopCD-Hidden` + `2x GQA-SWA(48)`** | `R (P2, P3, R-4)` | `BEA` обвалил `S_5` до `12.7%` и раздул RAM; `MoR T=3` и `GQA-SWA` проиграли равнопараметрическому `PureDP T=1`; `LoopCD` дал плоскую кривую | `calcite_v7/episodic_attn.py`, `calcite_v7/recurrent.py`, `calcite_v7/model.py` | [`Phase_R_Calcite_v7_Report.md`](reports/Phase_R_Calcite_v7_Report.md) |
| **`System-2` `CRAM+z` / `UEBR` / `UEBR+` (нейро-символьный решатель GSM8K без BPTT)** | `C, F, I, J, U, U+` | На `GSM8K BlindDev` чисто-символьный контроль `A3_no_lm` (`h=0`) давал `16.82%`, а замороженная `25M` нейросеть добавляла лишь `+1.23 п.п.`; на 1-шаговых OOD (`ASDiv-A`, `SVAMP`, `Calc-MAWPS`) многошаговый априор `UEBR` проигрывал простому `B0`/`unary` | `experiments/cram_gsm8k/`, `experiments/uebr_system2/`, `scripts/phase_u/`, `scripts/calcite_v7_dual_system.py` | [`Phase_U_Calcite_v7_System2_Report.md`](reports/Phase_U_Calcite_v7_System2_Report.md), [`Phase_U_Plus_DualSystem_And_LUT_Report.md`](reports/Phase_U_Plus_DualSystem_And_LUT_Report.md) |
| **`Calcite v8` (`ThinByteSkin d=128`, `V8_Zero_ChunkMLA`, `ChunkSlotMemory`, `DP D=64 nh=2`)** | `X (v8)` | Сужение байтового декодера дало `+0.09..+0.14 BPB`; удаление `ptr_conv1/2` и снятие `.detach()` обрушили `Needle` до `0%` и `S_5` со `100%` до `12%` | `archive_phase_x_v8/` | [`Phase_X_Calcite_v8_Falsification_Report.md`](reports/Phase_X_Calcite_v8_Falsification_Report.md) |
| **Однопоточный `Chunk-JEPA` / `STP` / `SIGReg` на сырой прозе** | `Y` | На `25M` не дал выигрыша по `Val` и общим zero-shot бенчмаркам (`ARC-E`, `PIQA`, `HellaSwag`, `LAMBADA`); авторегрессионный `CE` через `PureDP` уже неявно даёт локальное предсказание | `scripts/phase_y/` | [`Phase_Y_Calcite_JEPA_Report.md`](reports/Phase_Y_Calcite_JEPA_Report.md) |
| **Чисто-латентные мировые модели `Calcite-EWM v1/v2` и `O(1)` EBM-критики траекторий `Z3`** | `Z, Z2, Z3` | `EmbeddingGemma` (300M) на уникальном потоке оказался медленнее побайтового `v7`; в `Z3-v1/v2` обе 2-сидовые кампании не прошли `Stop-Crane` против `UEBR+` (`p >= 0.12` на `BlindDev`) из-за слабого семантического сигнала замороженной `25M` базы | `scripts/phase_z/`, `scripts/phase_z2/`, `scripts/phase_z3/` | [`Phase_Z_Calcite_EWM_Report.md`](reports/Phase_Z_Calcite_EWM_Report.md), [`Phase_Z2_Calcite_EWM_v2_Report.md`](reports/Phase_Z2_Calcite_EWM_v2_Report.md), [`Phase_Z3_Calcite_Hybrid_Critic_Report.md`](reports/Phase_Z3_Calcite_Hybrid_Critic_Report.md) |
| **`Calcite-X-Reasoner` (`NextLat`, `SettlingLoop`) и `Multi-Hop Slot Settling`** | `X5, X6` | `NextLat` не дал прироста; в `X6` голый `CrispSpaceByte + PureDP(n_h=4)` (`3.4M`) взял `66.73%` unseen multi-hop OOD против `33.1-34.7%` у слот-надстроек (`+1M` парам.) | `scripts/phase_x/` | JSON в `benchmarks/phase_x/phase_x5_reasoner_sft.json` и `phase_x6_multihop_slot_settling.json` |
| **Ранние прототипы `v10.4 .. v36`** | `Legacy` | Исходные эксперименты до формализации турниров Фазы A | `archive_v12_v36/` | [`docs/HISTORY.md`](HISTORY.md), `docs/legacy/` |

---

## 3. Ключевые методические уроки (не повторять)

1. **Масштаб данных и модели важнее новых обвесов на 25M:** на `S2_25M` и недообученном `S3_85M` (`23.4 B/param`) внешние бенчмарки рассуждений (`ARC-Challenge ~21%`, `WinoGrande ~50%`, `BoolQ AUROC ~0.48`) стоят на уровне шанса, и никакие надстройки (критики, JEPA, слот-мемори, лупинг) этот потолок не пробивают. Следующий реальный рывок - `70-100 B/param` на `S3_85M` или выход на `S4_300M`.
2. **Фиксируй `n_batches * eval_bs = 384` в `eval_val_memmap_bpb`:** изменение `eval_bs` при фиксированном `n_batches` вносит до `+0.165 BPB` смещения выборки.
3. **Не фильтруй train по 8-словным шинглам из `val_<domain>`:** в Фазе W стандартные лицензии (MIT/Apache/GPL) и типовые импорты выкинули `56%` `code_py`. Используй нормализованный хэш целого документа (как в [`scripts/build_corpus.py`](../scripts/build_corpus.py)).
4. **Windows WDDM потолок VRAM `<= 5,500 MB` (RTX 5060 8 GB):** выше `~5.8 GB` драйвер молча свопит в системную RAM с падением скорости в `5x`. Всегда держи `--vram-cap-mb 5500` и `gc.collect(); torch.cuda.empty_cache()` между стадиями.
5. **Точность `QuEST` vs `PackedLUT2BitLinear`:** в `quest_ternary_ste` обязателен `scale_1d.to(torch.float16).float()`, иначе расхождение на экспорте вырастает с `~1e-5` до `> 1e-3`.
