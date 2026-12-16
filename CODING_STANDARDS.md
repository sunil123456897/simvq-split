# CODING_STANDARDS.md — Стандарты ревью `Calcite`

Документ задаёт архитектурные и числовые границы при проверке диффов в [`calcite/`](calcite/), [`scripts/`](scripts/) и [`tests/`](tests/). Автоматические проверки (`ruff`, AST-изоляция, CPU `pytest`, размер `AGENTS.md`, UTF-8 и лимит staged-файлов) выполняются в [`scripts/repo_guardrail.py`](scripts/repo_guardrail.py).

## 1. Изоляция нейросетевого ядра (`calcite/`)
- Модули внутри `calcite/` работают исключительно над плотными тензорами и сырыми байтовыми `token_ids` (`0` `re`, `0` `ast`, `0` символьных парсеров и `0` обратных импортов из `scripts/`).
- Публичный фасад [`calcite/__init__.py`](calcite/__init__.py) остаётся глубоким и минимальным: без тонких `pass-through` обёрток, флагов-костылей (`use_v2_mode`, `skip_check`) и тихого глушения ошибок (`except: pass`).

## 2. Численная дисциплина, `2-bit LUT` и ускорители (`calcite/kernels/`)
- **Паритет стриминга:** любые правки `chunker.py`, `delta_product.py`, `dense_ptr.py`, `engram.py` или `streaming.py` обязаны держать `FP64` расхождение `forward()` vs `CalciteStreamEngine` `< 1e-10` и строго `O(1)` RAM.
- **Контракт `QuEST` и `PackedLUT2BitLinear`:** `quest_ternary_ste` обязан округлять шкалу через `float16` round-trip (`< 2e-5`, `argmax = 100%`). Проекции `lm_head`, `semantic_store.*`, `attnres_mixers`, `byte_engram`, `chunk_engram`, `beta_proj` и слои с `min(shape) < 32` остаются в FP16/BF16.
- **CUDA/Triton/C++ ядра:** барьеры `__syncthreads()` не ставятся в расходящихся ветках, вызовы `torch.cuda.synchronize()` защищены проверкой `device.type == "cuda" and torch.cuda.is_available()`, перед `eval` и экспортом веса разворачиваются через `unwrap_compiled_state_dict`.
- **Host-RAM `INT8` Engram:** `PackedINT8EngramTable(host_offload=True)` обязан сохранять буферы на CPU (`0.0 MB` GPU VRAM) при вызове `model.to("cuda")`.

## 3. Протокол экспериментов и отчётов
- Для кросс-масштабных замеров `eval_val_memmap_bpb` держи `n_batches * batch_size == 384`.
- Все утверждения о метриках и ускорениях подкрепляются воспроизводимым запуском и сохранённым JSON-артефактом; провалы и фальсификации фиксируются в [`docs/IDEAS_LEDGER.md`](docs/IDEAS_LEDGER.md) с указанием причины и ссылки на коммит.
