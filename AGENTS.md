# AGENTS.md — `Calcite`

## Active Architecture (`calcite/`)
- **Единый самодостаточный пакет [`calcite/`](calcite/):** объединяет `Calcite v7-Minimal` (`engram_enabled=False`) и `Calcite-X` (`engram_enabled=True`) с `0` внимания, `0` `RoPE` и `0` BPE-токенизатора:
  - [`calcite/chunker.py`](calcite/chunker.py): `CrispSpaceByte` (4-строчная UTF-8 маска с `0.00%` разрывов + `c_win8` + `0` encoder SSM + `1` decoder SSM).
  - [`calcite/delta_product.py`](calcite/delta_product.py): `GatedDeltaProductLayer(n_h=4) + KDA` + `BlockAttnRes` (`O(1)` состояние, `FP64` паритет стрим/форвард `< 1e-10`).
  - [`calcite/dense_ptr.py`](calcite/dense_ptr.py): `DensePtrV6Store` (`Ring512`, изоляция ствола через `.detach()`, все параметры `< 32` -> `100%` AdamW и автоматическая FP16-защита).
  - [`calcite/cartridge.py`](calcite/cartridge.py): `CalciteCartridge` + опциональная `CalciteSemanticHead` (0-backprop чисто-тензорные картриджи `ChunkJL`, блочный `self-IDF`, ингест до `1 MB+`).
  - [`calcite/engram.py`](calcite/engram.py): `ByteChunkEngram` (`ByteEngramModule` + `ChunkEngramModule` + `PackedINT8EngramTable` с выносом в CPU Host RAM, `0.0 MB` GPU VRAM).
  - [`calcite/quant.py`](calcite/quant.py): 2-битный base-3 `T-MAC LUT` (`PackedLUT2BitLinear`, `16x` сжатие матриц), `QuEST` (`scale_fp16` round-trip, паритет `< 2e-5`), гибридный экспорт `2-bit LUT + INT8 Host-RAM`.
  - [`calcite/model.py`](calcite/model.py), [`calcite/streaming.py`](calcite/streaming.py): единый `CalciteLM`, `CalciteStreamEngine`, тиры `S1_5M..S5_1B`, `grow_gstack_half_to_full`, `load_checkpoint`.
  - [`calcite/optim.py`](calcite/optim.py), [`calcite/training.py`](calcite/training.py): `MuonAdamWHybrid (polar4)`, `WSDLRSchedule`, `O(1)` Feistel `ShardedByteStream`, активационный чекпоинтинг (`mlp`/`full`), `torch.compile`, `torchrun` DDP + цельноматричный ZeRO-1 `DistributedMuonWrapper`.
  - [`calcite/kernels/`](calcite/kernels/): `fast_packed_lut.py` (CUDA/OpenMP T-MAC), `dp_triton.py`, `fast_triton_ops.py`, `fast_cpu_ops.py` (AVX-512F), `fast_stream.py` (2 статических CUDA-графа + CPU runner).
- **Боевые скрипты [`scripts/`](scripts/):** [`infer.py`](scripts/infer.py) (CLI `--info`, `--prompt`, `--build-cartridge`, `--cartridge`, `O(1)`-REPL), [`download_checkpoints.py`](scripts/download_checkpoints.py) (загрузка и SHA-256 весов из GitHub Releases `v7.0-weights`), [`train.py`](scripts/train.py) (претрейн + DDP + G-Stack + WSD), [`quantize.py`](scripts/quantize.py) (Arm0 KD `2-bit LUT` + `INT8 Engram`), [`eval.py`](scripts/eval.py) (`Val384`, `ValMD384`, `L2K`, скорость, `--external` HF), [`build_corpus.py`](scripts/build_corpus.py), [`repo_guardrail.py`](scripts/repo_guardrail.py).
- **Флагманские чекпоинты (GitHub Releases `v7.0-weights` -> [`checkpoints/`](checkpoints/)):**
  - `calcite_v7_s3_85m_md_2bit_lut.pt` (`32.17 MiB`, `85.47M`, `525.21 KB` @ `32K` BF16, `2,029 B/s` GPU / `667 B/s` CPU).
  - `calcite_v7_s2_25m_ep2_2bit_lut.pt` (`11.52 MiB`, `24.08M`, `311.45 KB` @ `32K` BF16, `2,655 B/s` GPU / `1,038 B/s` CPU).
  - `calcite_x_s2_25m_2gb_2bit_int8.pt` (`48.49 MiB`, `24.4M` dense `2-bit` GPU + `34.6M` `INT8` Host-RAM Engram, `0.0 MB` Engram VRAM).
- **История и архив идей:** [`docs/IDEAS_LEDGER.md`](docs/IDEAS_LEDGER.md) (карта всех выживших и фальсифицированных идей), [`docs/reports/`](docs/reports/) (`25` отчётов), [`docs/HISTORY.md`](docs/HISTORY.md), [`research/`](research/), JSON-протоколы в [`benchmarks/`](benchmarks/). Весь до-очисточный код всех 7 поколений (`225K` строк) сохранён в git-теге **`archive/pre-cleanup-v7-x6`**.

## Core Invariants
1. **Чистота ядра (`Zero-Cheat`):** `calcite/` оперирует строго плотными тензорами и сырыми UTF-8 `token_ids` (`0` `re`/`ast`, `0` импортов из `scripts/` или удалённых поколений).
2. **Точность стриминга и UTF-8:** `0.00%` разрывов многобайтовых символов, `O(1)` RAM (не растёт с длиной контекста), `FP64` паритет `forward()` vs `CalciteStreamEngine` `< 1e-10`.
3. **Квантование (`bf16_plus_post_quant`):** `quest_ternary_ste` выполняет точный `float16` round-trip шкалы (`< 2e-5` к `PackedLUT2BitLinear`, `argmax = 100%`), защищая в FP16/BF16 `lm_head`, `semantic_store.*`, `attnres_mixers`, `byte_engram`, `chunk_engram`, `beta_proj` и все проекции с `min(shape) < 32`.
4. **Честность замеров и WDDM:** в `eval_val_memmap_bpb` держи `n_batches * batch_size == 384` (смена `eval_bs` без пересчёта `n_batches` смещает выборку до `+0.165 BPB`). На RTX 5060 8 GB (Windows WDDM) держи `peak_vram <= 5,500 MB` и вызывай `cuda_cleanup()` между прогонами.

## Verification Commands
- **Полный гардрейл (pre-commit / CI):** `python -X utf8 -u scripts/repo_guardrail.py`
- **Тесты GPU + CPU:** `python -m pytest tests/test_calcite_core.py tests/test_calcite_scale.py tests/test_calcite_cli.py tests/test_calcite_cartridge.py -q`
- **Проверка CLI:** `python -X utf8 -u scripts/infer.py --info`
