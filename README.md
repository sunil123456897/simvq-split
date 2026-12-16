# Calcite — Пост-трансформерная байтовая архитектура с `O(1)` памятью

Бестокенизаторная языковая архитектура (`UTF-8`, `0.00%` разрывов многобайтовых символов) с постоянной по длине контекста памятью состояния (`O(1)` RAM), физическим `2-bit uint8` base-3 `T-MAC LUT` инференсом и опциональным `INT8` Host-RAM `ByteChunkEngram`.

## Ядро архитектуры (`calcite/`)
1. **`CrispSpaceByte` ([`calcite/chunker.py`](calcite/chunker.py)):** 4-строчная UTF-8 маска границ + чёткое 8-байтовое окно `c_win8` + `0` энкодерных SSM и `1` декодерный SSM (`0.00%` mid-UTF8 cuts).
2. **`PureDP(n_h=4) + KDA + BlockAttnRes` ([`calcite/delta_product.py`](calcite/delta_product.py), [`calcite/model.py`](calcite/model.py)):** линейная матричная память без внимания и без `RoPE`, `FP64` паритет стрим/форвард `< 1e-10`.
3. **`DensePtrV6Store` ([`calcite/dense_ptr.py`](calcite/dense_ptr.py)):** компактная кольцевая эпизодическая память (`Ring512`), изолированная от ствола через `.detach()`.
4. **`ByteChunkEngram` ([`calcite/engram.py`](calcite/engram.py), опционально в `Calcite-X`):** детерминированные N-грамм/чанк-таблицы, выгружаемые в CPU Host RAM как `INT8` (`0.0 MB` GPU VRAM на инференсе).
5. **Ускорители ([`calcite/kernels/`](calcite/kernels/)):** 2 статических CUDA-графа + Triton на GPU, однопоточный C++ `AVX-512F` на CPU, нативные CUDA/OpenMP ядра `2-bit T-MAC LUT`.

---

## Флагманские чекпоинты (`checkpoints/`)

| Чекпоинт | Параметры / Формат | Ключевые метрики (`VERIFIED`) | Кэш @ `32K` (`BF16`) | Скорость (`GPU / CPU t1`) |
| :--- | :--- | :--- | :--- | :--- |
| [`calcite_v7_s3_85m_md_2bit_lut.pt`](checkpoints/calcite_v7_s3_85m_md_2bit_lut.pt) | `85.47M`, `32.17 MiB` `2-bit LUT` (`27.45 MiB` футпринт) | `ValMD384 1.4201`, `Val384 1.5210`, `L32K 1.2803`, `PIQA 55.60%`, `HellaSwag 27.90%`, `LAMBADA 7.60%` (`ppl 2,103`) | `525.21 KB` (`2,246x < RoPE`) | `2,029 B/s` / `667 B/s` |
| [`calcite_v7_s2_25m_ep2_2bit_lut.pt`](checkpoints/calcite_v7_s2_25m_ep2_2bit_lut.pt) | `24.08M`, `11.52 MiB` `2-bit LUT` (`8.09 MiB` футпринт) | `Val384 1.5358`, `L32K 1.3080`, `ARC-E 30.47%`, `PIQA 52.39%` | `311.45 KB` (`1,841x < RoPE`) | `2,655 B/s` / `1,038 B/s` |
| [`calcite_x_s2_25m_2gb_2bit_int8.pt`](checkpoints/calcite_x_s2_25m_2gb_2bit_int8.pt) | `24.4M` dense (`8.68 MiB` GPU `2-bit`) + `34.6M` Engram (`35.77 MiB` Host-RAM `INT8`) | `ValMD384 1.4367`, `PIQA 54.30%`, `HellaSwag 28.10%`, `LAMBADA 7.20%` (`BF16: 8.40%`), `0.0 MB` Engram GPU VRAM | `316.7 KB` (`1,810x < RoPE`) | `O(1)` стрим |

---

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Инспекция и стриминг-инференс (GPU CUDA Graphs или CPU AVX-512F)
python -X utf8 -u scripts/infer.py --info
python -X utf8 -u scripts/infer.py --prompt "The capital of France is" --max-new-bytes 96
python -X utf8 -u scripts/infer.py --device cpu --prompt "Москва — столица России," --max-new-bytes 96
python -X utf8 -u scripts/infer.py --ckpt checkpoints/calcite_x_s2_25m_2gb_2bit_int8.pt --info

# 2. Оценка чекпоинта (Val384, ValMD384, L2048, скорость, опционально --external)
python -X utf8 -u scripts/eval.py --ckpt checkpoints/calcite_v7_s3_85m_md_2bit_lut.pt

# 3. Претрейн (Single-GPU или torchrun DDP + ZeRO-1 Muon + G-Stack + WSD)
python -X utf8 -u scripts/train.py --tier S3_85M --source data_cache/multidomain_s3_v1/manifest.json --save-dir data_cache/run_s3 --gstack --epochs 1.0

# 4. Квантование в 2-bit LUT (+ опциональный --pack-engram-int8 для Calcite-X)
python -X utf8 -u scripts/quantize.py --teacher-ckpt data_cache/run_s3/final.pt --source data_cache/multidomain_s3_v1/manifest.json --out-ckpt checkpoints/out_2bit.pt --out-json out_2bit.json

# 5. Полный локальный гардрейл и тесты
python -X utf8 -u scripts/repo_guardrail.py
python -m pytest tests/test_calcite_core.py tests/test_calcite_scale.py tests/test_calcite_cli.py -q
```

---

## Структура репозитория

```text
.
├── calcite/           # Самодостаточное ядро (model, chunker, delta_product, dense_ptr, engram, quant, streaming, optim, training, kernels/)
├── scripts/           # Боевые CLI: infer.py, train.py, quantize.py, eval.py, build_corpus.py, repo_guardrail.py
├── tests/             # Тесты ядра, масштабирования и CLI (test_calcite_core.py, test_calcite_scale.py, test_calcite_cli.py)
├── checkpoints/       # 3 актуальных флагманских чекпоинта (v7 25M, v7 85M, Calcite-X 25M+Engram)
├── docs/              # IDEAS_LEDGER.md, HISTORY.md и 25 исторических отчётов в docs/reports/
├── research/          # Исследовательские синтезы и журналы фаз
└── benchmarks/        # Зафиксированные JSON-результаты всех фаз и датасеты оценки
```

## История экспериментов и архив
- **Сводная карта всех идей (что сработало / что фальсифицировано и почему):** [`docs/IDEAS_LEDGER.md`](docs/IDEAS_LEDGER.md).
- **Полный архив кода всех 7 поколений (`225,501` строк, `40` чекпоинтов):** git-тег `archive/pre-cleanup-v7-x6` (`git show archive/pre-cleanup-v7-x6:<path>`).
- **Инженерные стандарты и отчёты:** [`AGENTS.md`](AGENTS.md), [`CODING_STANDARDS.md`](CODING_STANDARDS.md), [`docs/reports/`](docs/reports/).
