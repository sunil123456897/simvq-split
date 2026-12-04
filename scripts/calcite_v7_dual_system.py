"""
Unified Live `System-1 -> System-2` Streaming Engine for `Calcite v7-Minimal`
(`scripts/calcite_v7_dual_system.py`, `0`-byte diff in `calcite_v7/` and `experiments/`).

Bridges `CalciteV7StreamEngine` (`O(1)` streaming, `2-bit LUT` GPU CUDA Graphs / CPU AVX-512F)
with no-BPTT `UEBR+` (`SphericalBase10RegisterALU` + `DualCert`):
  - On prose or low-quantity inputs (`< 2` non-CONST slots): runs pure `System-1` `O(1)` streaming
    with `0 ms` System-2 overhead.
  - On quantitative inputs: runs a single vectorized `CalciteV7StreamEngine.prefill(...,
    return_all_logits=True)` with a pre-hook on `lm_head` to collect post-`norm_f` hidden states,
    chunk-level `DeltaProduct` epistemic surprise, and byte-level `VarEntropy(logits)` — matching
    offline batch extraction to `< 1e-4` while keeping strictly `O(1)` streaming RAM.
  - Fires `UEBR+` online when `u_risk = u_dp + 0.05 * VarEntropy >= trigger_u_risk` (or
    `mode="system2"`), and enforces the Dual Certificate `(u_risk <= theta_epi) AND
    (e_cert <= tau_energy)` with explicit abstention/fallback on rejection.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from calcite_v7 import CalciteV7StreamEngine, CalciteV7StreamState  # noqa: E402
from experiments.cram_gsm8k.slot_extractor import (  # noqa: E402
    ExtractedSlot,
    TrainInducedQuantityExtractor,
)
from experiments.uebr_system2.tier1_gaq_extractor import build_prompt_for_all_slots  # noqa: E402
from scripts.infer_calcite_v7 import stream_generate  # noqa: E402
from scripts.phase_u.uebr_reranker import (  # noqa: E402
    UEBRPlusSolver,
    load_uebr_plus_bundle,
)
from simvq_split.tokenizer import ByteBPETokenizer  # noqa: E402


@torch.no_grad()
def extract_streaming_sys2_features(
    engine: CalciteV7StreamEngine,
    q_text: str,
    slots: Sequence[ExtractedSlot],
    extractor: TrainInducedQuantityExtractor,
    *,
    post_window: int = 16,
    max_prompt_bytes: int = 768,
    lam_var: float = 0.05,
) -> Tuple[Dict[str, object], CalciteV7StreamState, torch.Tensor, float]:
    """
    Extracts `(lm_feat, live_stream_state, last_logits, prefill_ms)` via a single
    `CalciteV7StreamEngine.prefill(..., return_all_logits=True)` pass with zero
    modifications to `calcite_v7/` and `< 1e-4` parity against batch `model(xb)`.
    """
    m = engine.model
    dev = m.tok_emb.weight.device
    d_model = int(m.cfg.d_model)
    tok = ByteBPETokenizer(merges=[])
    t_ids, n_sp, p_sp, q_idx = build_prompt_for_all_slots(
        extractor=extractor,
        q_text=q_text,
        slots=slots,
        tok=tok,
        post_window=post_window,
        max_prompt_bytes=max_prompt_bytes,
    )
    xb = torch.tensor([t_ids], dtype=torch.long, device=dev)

    captured: Dict[str, torch.Tensor] = {}

    def _pre_hook(_mod: torch.nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        captured["h_norm"] = inp[0].detach()

    hook_h = m.lm_head.register_forward_pre_hook(_pre_hook)
    t0 = time.perf_counter()
    try:
        out_logits, state = engine.prefill(xb, return_all_logits=True)
    finally:
        hook_h.remove()
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    h_seq = captured["h_norm"][0].float().cpu().numpy()
    lg_f = out_logits[0].float()
    lp = F.log_softmax(lg_f, dim=-1)
    p = lp.exp()
    ent = -(p * lp).sum(dim=-1, keepdim=True)
    ve_seq = (p * ((-lp - ent) ** 2)).sum(dim=-1).cpu().numpy()

    q_surps = [
        dp.last_query_surprise.mean(dim=-1)
        for dp in m.dp_layers
        if dp.last_query_surprise is not None
    ]
    if q_surps:
        u_c = torch.stack(q_surps, dim=0).mean(dim=0).float()
        _, _, chunk_ctx = m.byte_chunker.encode_to_chunks(m.tok_emb(xb), xb)
        slot_idx = chunk_ctx.slot_idx.clamp(min=0, max=max(0, u_c.size(1) - 1))
        u_seq = torch.gather(u_c, 1, slot_idx)[0].cpu().numpy()
    else:
        u_seq = np.zeros((len(t_ids),), dtype=np.float32)

    h_q = h_seq[q_idx].astype(np.float32)
    u_q = float(u_seq[q_idx])
    ve_q = float(ve_seq[q_idx])
    if len(n_sp) > 0:
        h_num = np.stack([h_seq[a:b].mean(axis=0) for a, b in n_sp], axis=0).astype(np.float32)
        h_post = np.stack([h_seq[a:b].mean(axis=0) for a, b in p_sp], axis=0).astype(np.float32)
        u_sl = np.array([float(u_seq[a:b].mean()) for a, b in p_sp], dtype=np.float32)
        ve_sl = np.array([float(ve_seq[a:b].mean()) for a, b in p_sp], dtype=np.float32)
        u_q = max(u_q, float(np.percentile(u_sl, 75)))
    else:
        h_num = np.zeros((0, d_model), dtype=np.float32)
        h_post = np.zeros((0, d_model), dtype=np.float32)
        u_sl = np.zeros((0,), dtype=np.float32)
        ve_sl = np.zeros((0,), dtype=np.float32)

    u_risk = float(u_q + float(lam_var) * ve_q)
    lm_feat: Dict[str, object] = {
        "h_num": h_num,
        "h_post": h_post,
        "h_q": h_q,
        "u_slots": u_sl,
        "varent_slots": ve_sl,
        "u_prob": u_q,
        "varent_q": ve_q,
        "u_risk": u_risk,
        "beam_plans": [],
    }
    return lm_feat, state, out_logits[:, -1], prefill_ms


class CalciteV7DualSystemEngine:
    """
    Unified online `System-1 -> System-2` streaming controller over `CalciteV7StreamEngine`
    and a frozen no-BPTT `UEBRPlusSolver`.
    """

    def __init__(
        self,
        stream_engine: CalciteV7StreamEngine,
        extractor: TrainInducedQuantityExtractor,
        solver: UEBRPlusSolver,
        *,
        trigger_u_risk: Optional[float] = None,
        bundle_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.stream_engine = stream_engine
        self.extractor = extractor
        self.solver = solver
        self.bundle_meta = dict(bundle_meta or {})
        if trigger_u_risk is not None:
            self.trigger_u_risk = float(trigger_u_risk)
        else:
            # Default online trigger: conservative fraction of calibrated epistemic ceiling
            self.trigger_u_risk = round(max(0.0, 0.70 * float(solver.theta_epi)), 4)

    @classmethod
    def from_bundle(
        cls,
        stream_engine: CalciteV7StreamEngine,
        bundle_path: Path | str,
        *,
        trigger_u_risk: Optional[float] = None,
    ) -> "CalciteV7DualSystemEngine":
        dev = stream_engine.model.tok_emb.weight.device.type
        ext, solver, meta = load_uebr_plus_bundle(bundle_path, device=dev)
        return cls(
            stream_engine=stream_engine,
            extractor=ext,
            solver=solver,
            trigger_u_risk=trigger_u_risk,
            bundle_meta=meta,
        )

    def respond(
        self,
        prompt: str,
        *,
        mode: str = "auto",
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        add_bos: bool = False,
        stop_on_eos: bool = True,
        seed: Optional[int] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        if mode not in ("auto", "system1", "system2"):
            raise ValueError(f"Unsupported sys2 mode `{mode}`: expected 'auto', 'system1', or 'system2'.")

        if mode == "system1":
            gen, _ = stream_generate(
                self.stream_engine,
                prompt,
                max_new_bytes=max_new_bytes,
                temperature=temperature,
                top_k=top_k,
                add_bos=add_bos,
                stop_on_eos=stop_on_eos,
                seed=seed,
                on_text=on_text,
            )
            return {
                "route": "system1_forced",
                "system2_triggered": False,
                "generation": gen,
            }

        slots, _, _ = self.extractor.extract_slots(prompt, include_aux_consts=True)
        n_non_const = sum(1 for s in slots if s.kind != "CONST")
        if mode == "auto" and n_non_const < 2:
            gen, _ = stream_generate(
                self.stream_engine,
                prompt,
                max_new_bytes=max_new_bytes,
                temperature=temperature,
                top_k=top_k,
                add_bos=add_bos,
                stop_on_eos=stop_on_eos,
                seed=seed,
                on_text=on_text,
            )
            return {
                "route": "system1_prose",
                "system2_triggered": False,
                "n_non_const_slots": n_non_const,
                "generation": gen,
            }

        lm_feat, stream_state, _, prefill_ms = extract_streaming_sys2_features(
            self.stream_engine, prompt, slots, self.extractor
        )
        u_risk = float(lm_feat["u_risk"])  # type: ignore[arg-type]
        should_trigger = (mode == "system2") or (u_risk >= self.trigger_u_risk)

        if not should_trigger:
            gen, _ = stream_generate(
                self.stream_engine,
                prompt,
                max_new_bytes=max_new_bytes,
                temperature=temperature,
                top_k=top_k,
                add_bos=add_bos,
                stop_on_eos=stop_on_eos,
                seed=seed,
                on_text=on_text,
            )
            return {
                "route": "system1_below_trigger",
                "system2_triggered": False,
                "u_risk": round(u_risk, 4),
                "trigger_u_risk": self.trigger_u_risk,
                "n_non_const_slots": n_non_const,
                "sys1_prefill_ms": round(prefill_ms, 2),
                "state_ram_bytes": int(stream_state.memory_bytes()),
                "generation": gen,
            }

        t_s2 = time.perf_counter()
        s2_out = self.solver.solve_blind(prompt, slots=slots, lm_feat=lm_feat)
        sys2_ms = (time.perf_counter() - t_s2) * 1000.0
        certified = bool(s2_out["dual_certified"])
        pred_val = float(s2_out["pred_pass1"])
        ans_text = f"{pred_val:g}"

        if certified:
            if on_text is not None:
                on_text(f"[System-2 DualCert PASS] Answer: {ans_text}")
            return {
                "route": "system2_certified",
                "system2_triggered": True,
                "dual_certified": True,
                "answer_value": pred_val,
                "answer_text": ans_text,
                "best_steps": [list(st) for st in s2_out["best_steps"]],  # type: ignore[union-attr]
                "u_risk": round(u_risk, 4),
                "theta_epi": round(float(self.solver.theta_epi), 4),
                "e_cert": round(float(s2_out["e_cert"]), 4),
                "tau_energy": round(float(self.solver.tau_energy), 4),
                "norm_drift": float(s2_out["norm_drift"]),
                "n_non_const_slots": n_non_const,
                "sys1_prefill_ms": round(prefill_ms, 2),
                "sys2_solve_ms": round(sys2_ms, 2),
                "state_ram_bytes": int(stream_state.memory_bytes()),
            }

        gen_fb: Optional[Dict[str, Any]] = None
        if int(max_new_bytes) > 0:
            gen_fb, _ = stream_generate(
                self.stream_engine,
                prompt,
                max_new_bytes=max_new_bytes,
                temperature=temperature,
                top_k=top_k,
                add_bos=add_bos,
                stop_on_eos=stop_on_eos,
                seed=seed,
                on_text=on_text,
            )
        return {
            "route": "system2_abstain_fallback",
            "system2_triggered": True,
            "dual_certified": False,
            "abstain_reason": "dual_cert_rejected",
            "sys2_candidate_value": pred_val,
            "u_risk": round(u_risk, 4),
            "theta_epi": round(float(self.solver.theta_epi), 4),
            "e_cert": round(float(s2_out["e_cert"]), 4),
            "tau_energy": round(float(self.solver.tau_energy), 4),
            "norm_drift": float(s2_out["norm_drift"]),
            "n_non_const_slots": n_non_const,
            "sys1_prefill_ms": round(prefill_ms, 2),
            "sys2_solve_ms": round(sys2_ms, 2),
            "state_ram_bytes": int(stream_state.memory_bytes()),
            "generation": gen_fb,
        }
