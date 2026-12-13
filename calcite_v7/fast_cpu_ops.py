"""
Single-thread AVX-512F / AVX2 C++ streaming inference kernels for `Calcite v7-Minimal`
(`calcite_v7/fast_cpu_ops.py`, Phase S-Infer).

Eliminates Python/ATen per-byte dispatch overhead on CPU (`B=1` streaming) with zero
per-step heap allocations and strict single-threaded execution (no OpenMP fork overhead):
1. `dp_scan_cpu`: in-place L1-resident DeltaProduct Householder scan (`step()` & `prefill()`).
2. `ssm_step_cpu`: chronological 4-tap depthwise conv + SiLU + EMA + RMSNorm * SiLU(g).
3. `denseptr_push_byte_cpu`: chronological `ring_tok` shift + int64 3/4-gram hash write.
4. `denseptr_read_step_cpu`: full `DensePtr v3/v4/v5/v6` scoring, deterministic top-K,
   stack-allocated `4x20` payload conv1/conv2, continuation lock-on, vocab scatter,
   `ev_feat_5`, and sparse `mem_emb` read-back (`<= 80` axpys instead of dense `V x D`).
5. `denseptr_fuse_logits_cpu`: single-pass `log_softmax` + `logaddexp` + greedy `argmax`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from kernels.fast_packed_lut import _ensure_windows_msvc_env, _has_python_headers

_CPU_BUILD_ERROR: str | None = None
_CPU_ISA_NAME: str = "unavailable"

_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

inline float dot_f32(const float* a, const float* b, int64_t n) {
    int64_t i = 0;
    float sum = 0.0f;
#if defined(__AVX512F__)
    if (n >= 16) {
        __m512 acc = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
        }
        sum += _mm512_reduce_add_ps(acc);
    }
    if (i + 8 <= n) {
        __m256 acc2 = _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc2);
        sum += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
        i += 8;
    }
#elif defined(__AVX2__)
    if (n >= 8) {
        __m256 acc = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, acc);
        sum += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    }
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_f32(float* y, const float* x, float alpha, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    if (n >= 16) {
        const __m512 va = _mm512_set1_ps(alpha);
        for (; i + 16 <= n; i += 16) {
            const __m512 vy = _mm512_loadu_ps(y + i);
            const __m512 vx = _mm512_loadu_ps(x + i);
            _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, vx, vy));
        }
    }
    if (i + 8 <= n) {
        const __m256 va2 = _mm256_set1_ps(alpha);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va2, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        i += 8;
    }
#elif defined(__AVX2__)
    if (n >= 8) {
        const __m256 va = _mm256_set1_ps(alpha);
        for (; i + 8 <= n; i += 8) {
            const __m256 vy = _mm256_loadu_ps(y + i);
            const __m256 vx = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
        }
    }
#endif
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

inline void mul_inplace_f32(float* y, const float* x, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    if (n >= 16) {
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), _mm512_loadu_ps(x + i)));
        }
    }
    if (i + 8 <= n) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
        i += 8;
    }
#elif defined(__AVX2__)
    if (n >= 8) {
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
        }
    }
#endif
    for (; i < n; ++i) {
        y[i] *= x[i];
    }
}

inline void rms_norm_raw_f32(const float* x, const float* w, float* dst, int64_t n, float eps) {
    const float sq = dot_f32(x, x, n);
    const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(n) + eps);
    int64_t i = 0;
#if defined(__AVX512F__)
    if (n >= 16) {
        const __m512 vi = _mm512_set1_ps(inv_rms);
        for (; i + 16 <= n; i += 16) {
            const __m512 vx = _mm512_loadu_ps(x + i);
            const __m512 vw = _mm512_loadu_ps(w + i);
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(vx, vi), vw));
        }
    }
    if (i + 8 <= n) {
        const __m256 vi2 = _mm256_set1_ps(inv_rms);
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(vx, vi2), vw));
        i += 8;
    }
#elif defined(__AVX2__)
    if (n >= 8) {
        const __m256 vi2 = _mm256_set1_ps(inv_rms);
        for (; i + 8 <= n; i += 8) {
            const __m256 vx = _mm256_loadu_ps(x + i);
            const __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(vx, vi2), vw));
        }
    }
#endif
    for (; i < n; ++i) {
        dst[i] = x[i] * inv_rms * w[i];
    }
}

inline void dp_safe_unit_raw_f32(const float* src, float* dst, int64_t n) {
    const float inv = 1.0f / std::sqrt(dot_f32(src, src, n) + 1e-6f);
    int64_t i = 0;
#if defined(__AVX512F__)
    if (n >= 16) {
        const __m512 vi = _mm512_set1_ps(inv);
        for (; i + 16 <= n; i += 16) {
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vi));
        }
    }
    if (i + 8 <= n) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(src + i), _mm256_set1_ps(inv)));
        i += 8;
    }
#endif
    for (; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float clamp_f32(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline void safe_unit_denseptr(const float* src, float* dst, int64_t n) {
    const float nsq = dot_f32(src, src, n);
    const float inv = 1.0f / std::max(std::sqrt(nsq), 1e-6f);
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = src[i] * inv;
    }
}

}  // namespace

std::string cpu_ops_isa_name() {
#if defined(__AVX512F__)
    return "AVX512F";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "SCALAR";
#endif
}

std::vector<torch::Tensor> dp_scan_cpu(
    torch::Tensor S_mat,
    torch::Tensor q_m,
    torch::Tensor k_m,
    torch::Tensor v_m,
    torch::Tensor b_m,
    torch::Tensor a_m,
    bool need_hist
) {
    TORCH_CHECK(!S_mat.is_cuda() && S_mat.scalar_type() == torch::kFloat32 && S_mat.is_contiguous(), "S_mat cpu f32 contiguous");
    const int64_t M = q_m.size(0);
    const int64_t BH = q_m.size(1);
    const int64_t D = q_m.size(2);
    const int64_t N_H = k_m.size(2);
    TORCH_CHECK(D <= 64, "dp_scan_cpu supports D <= 64");

    auto out_m = torch::empty({M, BH, D}, q_m.options());
    auto u_m = torch::empty({M, BH}, q_m.options());
    auto hist_m = need_hist
        ? torch::empty({M, BH, D, D}, q_m.options())
        : torch::empty({0}, q_m.options());

    float* S_ptr = S_mat.data_ptr<float>();
    const float* q_ptr = q_m.data_ptr<float>();
    const float* k_ptr = k_m.data_ptr<float>();
    const float* v_ptr = v_m.data_ptr<float>();
    const float* b_ptr = b_m.data_ptr<float>();
    const float* a_ptr = a_m.data_ptr<float>();
    float* o_ptr = out_m.data_ptr<float>();
    float* u_ptr = u_m.data_ptr<float>();
    float* h_ptr = need_hist ? hist_m.data_ptr<float>() : nullptr;

    const float inv_d = 1.0f / static_cast<float>(D);
    const float inv_nh = 1.0f / static_cast<float>(N_H);
    const int64_t mat_sz = D * D;
    alignas(64) float r_vec[64];

    for (int64_t bh = 0; bh < BH; ++bh) {
        float* S_bh = S_ptr + bh * mat_sz;
        for (int64_t m = 0; m < M; ++m) {
            const float* am = a_ptr + (m * BH + bh) * D;
            for (int64_t row = 0; row < D; ++row) {
                mul_inplace_f32(S_bh + row * D, am, D);
            }
            float u_acc = 0.0f;
            for (int64_t j = 0; j < N_H; ++j) {
                const float* kj = k_ptr + ((m * BH + bh) * N_H + j) * D;
                const float* vj = v_ptr + ((m * BH + bh) * N_H + j) * D;
                const float bj = b_ptr[(m * BH + bh) * N_H + j];
                const float v_sq = dot_f32(vj, vj, D);
                const float sv = 1.0f / std::sqrt(1.0f + v_sq * inv_d);
                float r_sq = 0.0f;
                for (int64_t row = 0; row < D; ++row) {
                    const float p = dot_f32(S_bh + row * D, kj, D);
                    const float rv = vj[row] * sv - p;
                    r_vec[row] = rv;
                    r_sq += rv * rv;
                }
                u_acc += std::sqrt(r_sq * inv_d + 1e-8f);
                for (int64_t row = 0; row < D; ++row) {
                    axpy_f32(S_bh + row * D, kj, bj * r_vec[row], D);
                }
            }
            if (need_hist) {
                std::memcpy(h_ptr + (m * BH + bh) * mat_sz, S_bh, static_cast<size_t>(mat_sz) * sizeof(float));
            }
            const float* qm = q_ptr + (m * BH + bh) * D;
            float* om = o_ptr + (m * BH + bh) * D;
            for (int64_t row = 0; row < D; ++row) {
                om[row] = dot_f32(S_bh + row * D, qm, D);
            }
            const float uv = u_acc * inv_nh;
            u_ptr[m * BH + bh] = uv > 1.5f ? 1.5f : uv;
        }
    }
    return {out_m, u_m, hist_m};
}

torch::Tensor ssm_step_cpu(
    torch::Tensor u_t,
    torch::Tensor g_t,
    torch::Tensor a_t,
    torch::Tensor s_state,
    torch::Tensor ring_u,
    torch::Tensor conv_w,
    torch::Tensor conv_b,
    torch::Tensor ssm_norm_w,
    double eps
) {
    const int64_t D = u_t.size(-1);
    auto out = torch::empty({1, D}, u_t.options());

    const float* u = u_t.data_ptr<float>();
    const float* g = g_t.data_ptr<float>();
    const float* a = a_t.data_ptr<float>();
    float* s = s_state.data_ptr<float>();
    float* r0 = ring_u.data_ptr<float>();
    float* r1 = r0 + D;
    float* r2 = r0 + 2 * D;
    const float* cw = conv_w.data_ptr<float>();
    const bool has_b = conv_b.numel() >= D;
    const float* cb = has_b ? conv_b.data_ptr<float>() : nullptr;
    const float* nw = ssm_norm_w.data_ptr<float>();
    float* o = out.data_ptr<float>();

    float sq_sum = 0.0f;
    for (int64_t i = 0; i < D; ++i) {
        const float* wi = cw + i * 4;
        float uc = r0[i] * wi[0] + r1[i] * wi[1] + r2[i] * wi[2] + u[i] * wi[3];
        if (has_b) {
            uc += cb[i];
        }
        r0[i] = r1[i];
        r1[i] = r2[i];
        r2[i] = u[i];
        const float u_act = silu_f32(uc);
        const float ai = a[i];
        const float si = ai * s[i] + (1.0f - ai) * u_act;
        s[i] = si;
        sq_sum += si * si;
    }
    const float inv_rms = 1.0f / std::sqrt(sq_sum / static_cast<float>(D) + static_cast<float>(eps));
    for (int64_t i = 0; i < D; ++i) {
        o[i] = (s[i] * inv_rms * nw[i]) * silu_f32(g[i]);
    }
    return out;
}

void denseptr_push_byte_cpu(
    int64_t tok_id,
    int64_t z_w_ptr,
    int64_t z_q_ptr,
    torch::Tensor ng3,
    torch::Tensor ng4,
    torch::Tensor w_sw,
    torch::Tensor w_sq,
    torch::Tensor ring_tok,
    torch::Tensor ring_zw,
    torch::Tensor ring_zq,
    int64_t hash_buckets
) {
    TORCH_CHECK(tok_id >= 0, "denseptr_push_byte_cpu: tok_id must be non-negative");
    TORCH_CHECK(hash_buckets > 0, "denseptr_push_byte_cpu: hash_buckets must be positive");
    const int64_t P = ring_tok.size(1);
    const int64_t d_h = ng3.size(1);
    const int64_t lex_dim = 2 * d_h;

    int16_t* rt = ring_tok.data_ptr<int16_t>();
    const int64_t t0 = tok_id;
    const int64_t t1 = static_cast<int64_t>(rt[P - 1]);
    const int64_t t2 = static_cast<int64_t>(rt[P - 2]);
    const int64_t t3 = static_cast<int64_t>(rt[P - 3]);
    for (int64_t p = 0; p < P - 1; ++p) {
        rt[p] = rt[p + 1];
    }
    rt[P - 1] = static_cast<int16_t>(t0);

    const bool v3 = (t0 >= 3) && (t1 >= 3) && (t2 >= 3);
    const bool v4 = v3 && (t3 >= 3);
    const int64_t raw3 = t0 * 1009 + t1 * 263 + t2 * 67 + 17;
    const int64_t raw4 = t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53;
    const bool pow2 = (hash_buckets & (hash_buckets - 1)) == 0;
    const int64_t h3 = pow2 ? (raw3 & (hash_buckets - 1)) : (((raw3 % hash_buckets) + hash_buckets) % hash_buckets);
    const int64_t h4 = pow2 ? (raw4 & (hash_buckets - 1)) : (((raw4 % hash_buckets) + hash_buckets) % hash_buckets);

    const float* ng3_row = ng3.data_ptr<float>() + h3 * d_h;
    const float* ng4_row = ng4.data_ptr<float>() + h4 * d_h;
    const float* sw = w_sw.data_ptr<float>();
    const float* sq = w_sq.data_ptr<float>();
    float* zw_dst = ring_zw.data_ptr<float>() + z_w_ptr * lex_dim;
    float* zq_dst = ring_zq.data_ptr<float>() + z_q_ptr * lex_dim;

    const float sw0 = v3 ? sw[0] : 0.0f;
    const float sw1 = v4 ? sw[1] : 0.0f;
    const float sq0 = v3 ? sq[0] : 0.0f;
    const float sq1 = v4 ? sq[1] : 0.0f;
    for (int64_t d = 0; d < d_h; ++d) {
        const float u3 = ng3_row[d];
        const float u4 = ng4_row[d];
        zw_dst[d] = sw0 * u3;
        zw_dst[d_h + d] = sw1 * u4;
        zq_dst[d] = sq0 * u3;
        zq_dst[d_h + d] = sq1 * u4;
    }
}

std::vector<torch::Tensor> denseptr_read_step_cpu(
    torch::Tensor ring_zq,
    torch::Tensor q_sem_raw,
    torch::Tensor q_ptr_raw,
    torch::Tensor q_sink_mod,
    torch::Tensor k_lex,
    torch::Tensor k_sem,
    torch::Tensor payload_tok,
    torch::Tensor b_slot,
    torch::Tensor write_chunk_pos,
    torch::Tensor write_byte_pos,
    torch::Tensor valid_slot,
    torch::Tensor ring_tok,
    torch::Tensor ptr_tok_emb,
    torch::Tensor ptr_conv1_w,
    torch::Tensor ptr_conv1_b,
    torch::Tensor ptr_conv2_w,
    torch::Tensor ptr_conv2_b,
    torch::Tensor ptr_k_norm_w,
    double ptr_k_norm_eps,
    torch::Tensor tok_emb_w,
    torch::Tensor lex_scale_logit,
    torch::Tensor sem_scale_logit,
    torch::Tensor ptr_scale_logit,
    torch::Tensor cont_match_logit,
    torch::Tensor null_bias,
    torch::Tensor null_len_logit,
    torch::Tensor recency_logit,
    int64_t version_id,
    int64_t n_cur,
    int64_t cur_chunk_idx,
    int64_t cur_byte_idx,
    int64_t top_k,
    int64_t min_byte_lag
) {
    const int64_t vocab_size = tok_emb_w.size(0);
    const int64_t d_model = tok_emb_w.size(1);
    const bool has_mem_read = (version_id == 5 || version_id == 6);

    auto copy_probs = torch::zeros({1, vocab_size}, ring_zq.options());
    auto c_hit_t = torch::zeros({1, 1}, ring_zq.options());
    auto has_vis_t = torch::zeros({1, 1}, ring_zq.options());
    auto ev_feat_5 = torch::zeros({1, 5}, ring_zq.options());
    auto mem_emb = torch::zeros({1, d_model}, ring_zq.options());

    if (n_cur <= 0) {
        return {copy_probs, c_hit_t, has_vis_t, ev_feat_5, mem_emb};
    }

    const int64_t W_q = ring_zq.size(1);
    const int64_t lex_dim = ring_zq.size(2);
    const int64_t d_h = lex_dim / 2;
    const int64_t sem_dim = k_sem.size(2);
    const int64_t P = payload_tok.size(2);
    const int64_t ptr_dim = q_ptr_raw.size(-1);
    const int64_t K_cur = std::min(top_k, n_cur);
    TORCH_CHECK(d_h <= 64 && sem_dim <= 64 && ptr_dim <= 32 && P <= 32 && K_cur <= 8, "DensePtr CPU shape limit");

    // 1. Query lexical & semantic unit vectors
    alignas(64) float pq3[64], pq4[64], ql3[64], ql4[64], q_sem[64], q_ptr[32];
    std::memset(pq3, 0, static_cast<size_t>(d_h) * sizeof(float));
    std::memset(pq4, 0, static_cast<size_t>(d_h) * sizeof(float));
    const float* rzq_p = ring_zq.data_ptr<float>();
    for (int64_t w = 0; w < W_q; ++w) {
        const float* row = rzq_p + w * lex_dim;
        for (int64_t d = 0; d < d_h; ++d) {
            pq3[d] += row[d];
            pq4[d] += row[d_h + d];
        }
    }
    const float inv_wq = 1.0f / static_cast<float>(W_q);
    for (int64_t d = 0; d < d_h; ++d) {
        pq3[d] *= inv_wq;
        pq4[d] *= inv_wq;
    }
    safe_unit_denseptr(pq3, ql3, d_h);
    safe_unit_denseptr(pq4, ql4, d_h);
    safe_unit_denseptr(q_sem_raw.data_ptr<float>(), q_sem, sem_dim);
    safe_unit_denseptr(q_ptr_raw.data_ptr<float>(), q_ptr, ptr_dim);

    // 2. Version-exact scalar parameters
    const float* lsl = lex_scale_logit.data_ptr<float>();
    const float s_lex3 = clamp_f32(softplus_f32(lsl[0]), 2.0f, 24.0f);
    const float s_lex4 = clamp_f32(softplus_f32(lsl[1]), 2.0f, 24.0f);
    const float ptr_scale = clamp_f32(softplus_f32(ptr_scale_logit.data_ptr<float>()[0]), 2.0f, 24.0f);
    const float cont_scale = clamp_f32(softplus_f32(cont_match_logit.data_ptr<float>()[0]), 0.0f, 10.0f);
    const float null_base = clamp_f32(null_bias.data_ptr<float>()[0], -4.0f, 14.0f);

    const bool sem_sp = (version_id == 6);
    const bool sqrt_l1p = (version_id == 6);
    const bool mask_ws_eq1 = (version_id == 6);
    const float s_sem = clamp_f32(
        softplus_f32(sem_scale_logit.data_ptr<float>()[0]),
        sem_sp ? 0.0f : 0.5f,
        sem_sp ? 6.0f : 8.0f
    );
    const float null_len_c = clamp_f32(
        softplus_f32(null_len_logit.data_ptr<float>()[0]),
        sqrt_l1p ? 0.20f : 0.5f,
        sqrt_l1p ? 0.90f : 2.0f
    );
    const float rec_raw = softplus_f32(recency_logit.data_ptr<float>()[0]);
    const float gamma_rec = (version_id == 3)
        ? clamp_f32(rec_raw, 0.0f, 12.0f)
        : (4.0f * clamp_f32(rec_raw, 0.0f, 7.0f));
    const float mg_slope = (version_id == 3) ? 14.0f : 16.0f;
    const float mg_shift = (version_id == 3) ? 0.22f : 0.24f;
    const float rec_slope = (version_id == 3) ? 2.0f : 1.5f;
    const float rec_shift = (version_id == 3) ? 0.0f : ((version_id == 6) ? 1.0f : 1.2f);

    const int64_t byte_thresh = cur_byte_idx - min_byte_lag;
    const float c_denom = static_cast<float>(cur_chunk_idx > 1 ? cur_chunk_idx : 1);

    // 3. Score all n_cur slots in L2-resident thread_local scratch
    thread_local std::vector<float> sim_m_buf;
    thread_local std::vector<float> sr_m_buf;
    thread_local std::vector<uint8_t> vis_buf;
    if (static_cast<int64_t>(sim_m_buf.size()) < n_cur) {
        sim_m_buf.resize(static_cast<size_t>(n_cur));
        sr_m_buf.resize(static_cast<size_t>(n_cur));
        vis_buf.resize(static_cast<size_t>(n_cur));
    }

    const float* kl_p = k_lex.data_ptr<float>();
    const float* ks_p = k_sem.data_ptr<float>();
    const float* bs_p = b_slot.data_ptr<float>();
    const int32_t* wc_p = write_chunk_pos.data_ptr<int32_t>();
    const int32_t* wb_p = write_byte_pos.data_ptr<int32_t>();
    const bool* vs_p = valid_slot.data_ptr<bool>();

    int64_t n_vis = 0;
    float s_max_acc = -1e30f;
    float lex_max_acc = -1e30f;

    for (int64_t n = 0; n < n_cur; ++n) {
        const bool vis_n = vs_p[n] && (static_cast<int64_t>(wb_p[n]) <= byte_thresh);
        vis_buf[n] = vis_n ? 1 : 0;
        if (!vis_n) {
            sim_m_buf[n] = -1e4f;
            sr_m_buf[n] = -1e4f;
            continue;
        }
        const float* kl_n = kl_p + n * lex_dim;
        const float cos3 = dot_f32(ql3, kl_n, d_h);
        const float cos4 = dot_f32(ql4, kl_n + d_h, d_h);
        const float cos_sem = dot_f32(q_sem, ks_p + n * sem_dim, sem_dim);
        const float cos_sem_eff = sem_sp ? (softplus_f32(6.0f * (cos_sem - 0.20f)) / 6.0f) : cos_sem;
        const float bs = bs_p[n];
        const float sim = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem_eff + bs;
        const float cos_lex_avg = 0.5f * (cos3 + cos4);
        const float mg = sigmoid_f32(mg_slope * (cos_lex_avg - mg_shift)) * sigmoid_f32(rec_slope * (bs + rec_shift));
        const float rel_pos = clamp_f32(static_cast<float>(wc_p[n]) / c_denom, 0.0f, 1.0f);
        const float sr = sim + gamma_rec * mg * rel_pos;

        sim_m_buf[n] = sim;
        sr_m_buf[n] = sr;
        n_vis += 1;
        if (sim > s_max_acc) s_max_acc = sim;
        if (cos_lex_avg > lex_max_acc) lex_max_acc = cos_lex_avg;
    }

    const bool has_vis = n_vis > 0;
    const float qsm = q_sink_mod.data_ptr<float>()[0];
    const float l1p = std::log1p(static_cast<float>(n_vis));
    const float s_null = null_base + qsm + null_len_c * (sqrt_l1p ? std::sqrt(l1p) : l1p);
    const float s_max = has_vis ? s_max_acc : s_null;
    const float m_hit = std::max(s_null, s_max);
    const float exp_null = std::exp(clamp_f32(s_null - m_hit, -60.0f, 20.0f));
    float sum_sim = 0.0f;
    if (has_vis) {
        for (int64_t n = 0; n < n_cur; ++n) {
            if (vis_buf[n]) {
                sum_sim += std::exp(clamp_f32(sim_m_buf[n] - m_hit, -60.0f, 20.0f));
            }
        }
    }
    const float c_hit = clamp_f32(sum_sim / std::max(exp_null + sum_sim, 1e-6f), 0.0f, 1.0f);
    c_hit_t.data_ptr<float>()[0] = c_hit;
    has_vis_t.data_ptr<float>()[0] = has_vis ? 1.0f : 0.0f;

    if (!has_vis) {
        return {copy_probs, c_hit_t, has_vis_t, ev_feat_5, mem_emb};
    }

    // 4. Deterministic smallest-index top-K
    int64_t top_idx[8];
    float top_val[8];
    uint8_t top_vis[8];
    for (int64_t k = 0; k < K_cur; ++k) {
        int64_t best_i = 0;
        float best_v = -1e30f;
        for (int64_t n = 0; n < n_cur; ++n) {
            bool used = false;
            for (int64_t prev = 0; prev < k; ++prev) {
                if (top_idx[prev] == n) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            if (sr_m_buf[n] > best_v) {
                best_v = sr_m_buf[n];
                best_i = n;
            }
        }
        top_idx[k] = best_i;
        top_val[k] = best_v;
        top_vis[k] = vis_buf[best_i];
    }

    float tv_max = -1e30f;
    for (int64_t k = 0; k < K_cur; ++k) {
        const float v_k = top_vis[k] ? top_val[k] : -1e4f;
        if (v_k > tv_max) tv_max = v_k;
    }
    float p_slot[8];
    float exp_slot_sum = 0.0f;
    for (int64_t k = 0; k < K_cur; ++k) {
        if (top_vis[k]) {
            p_slot[k] = std::exp(clamp_f32(top_val[k] - tv_max, -60.0f, 20.0f));
            exp_slot_sum += p_slot[k];
        } else {
            p_slot[k] = 0.0f;
        }
    }
    const float inv_slot_sum = 1.0f / std::max(exp_slot_sum, 1e-6f);
    for (int64_t k = 0; k < K_cur; ++k) {
        p_slot[k] *= inv_slot_sum;
    }

    // 5. Stack-allocated payload conv1(k=5,pad=2)+conv2(k=3,pad=1)+norm+ptr_logits+continuation
    const int16_t* pay_all = payload_tok.data_ptr<int16_t>();
    const int16_t* rt = ring_tok.data_ptr<int16_t>();
    const int32_t prev1 = static_cast<int32_t>(rt[P - 1]);
    const int32_t prev2 = static_cast<int32_t>(rt[P - 2]);
    const int32_t prev3 = static_cast<int32_t>(rt[P - 3]);
    const int32_t p1_raw = prev1 - 3;
    const bool p1_ws = (prev1 >= 3) && (p1_raw == 0x20 || (p1_raw >= 0x09 && p1_raw <= 0x0D));

    const float* p_emb_w = ptr_tok_emb.data_ptr<float>();
    const float* c1_w_raw = ptr_conv1_w.data_ptr<float>();
    const float* c1_b = ptr_conv1_b.data_ptr<float>();
    const float* c2_w_raw = ptr_conv2_w.data_ptr<float>();
    const float* c2_b = ptr_conv2_b.data_ptr<float>();
    const float* pn_w = ptr_k_norm_w.data_ptr<float>();
    const float pn_eps = static_cast<float>(ptr_k_norm_eps);
    const float* te_w = tok_emb_w.data_ptr<float>();

    // Accept pre-transposed (co, k, ci) directly for zero-copy AVX-512F dot_f32,
    // or transpose legacy (co, ci, k) once into stack storage (< 1 us).
    const bool c1_is_pt = (ptr_conv1_w.size(1) == 5 && ptr_conv1_w.size(2) == ptr_dim);
    const bool c2_is_pt = (ptr_conv2_w.size(1) == 3 && ptr_conv2_w.size(2) == ptr_dim);
    alignas(64) float c1_wt_stack[32 * 5 * 32];
    alignas(64) float c2_wt_stack[32 * 3 * 32];
    const float* c1_wt = c1_w_raw;
    const float* c2_wt = c2_w_raw;
    if (!c1_is_pt) {
        for (int64_t co = 0; co < ptr_dim; ++co) {
            for (int64_t ci = 0; ci < ptr_dim; ++ci) {
                const float* src = c1_w_raw + (co * ptr_dim + ci) * 5;
                for (int64_t tap = 0; tap < 5; ++tap) {
                    c1_wt_stack[(co * 5 + tap) * ptr_dim + ci] = src[tap];
                }
            }
        }
        c1_wt = c1_wt_stack;
    }
    if (!c2_is_pt) {
        for (int64_t co = 0; co < ptr_dim; ++co) {
            for (int64_t ci = 0; ci < ptr_dim; ++ci) {
                const float* src = c2_w_raw + (co * ptr_dim + ci) * 3;
                for (int64_t tap = 0; tap < 3; ++tap) {
                    c2_wt_stack[(co * 3 + tap) * ptr_dim + ci] = src[tap];
                }
            }
        }
        c2_wt = c2_wt_stack;
    }

    float* cp_out = copy_probs.data_ptr<float>();
    float* me_out = mem_emb.data_ptr<float>();
    float cont_mass = 0.0f;

    alignas(64) float emb_pad[(32 + 4) * 32];
    alignas(64) float x1_pad[(32 + 2) * 32];
    alignas(64) float x2_p[32];
    float ptr_lg[32];
    int32_t tok_k[32];
    uint8_t eq12_k[32];
    const int64_t k5_dim = 5 * ptr_dim;
    const int64_t k3_dim = 3 * ptr_dim;
    std::memset(emb_pad, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(emb_pad + (P + 2) * ptr_dim, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(x1_pad, 0, static_cast<size_t>(ptr_dim) * sizeof(float));
    std::memset(x1_pad + (P + 1) * ptr_dim, 0, static_cast<size_t>(ptr_dim) * sizeof(float));

    for (int64_t k = 0; k < K_cur; ++k) {
        if (p_slot[k] <= 0.0f) continue;
        const int16_t* pay_k = pay_all + top_idx[k] * P;
        for (int64_t p = 0; p < P; ++p) {
            int32_t tid = static_cast<int32_t>(pay_k[p]);
            if (tid < 0) tid = 0;
            if (tid >= vocab_size) tid = static_cast<int32_t>(vocab_size - 1);
            tok_k[p] = tid;
            std::memcpy(
                emb_pad + (p + 2) * ptr_dim,
                p_emb_w + static_cast<int64_t>(tid) * ptr_dim,
                static_cast<size_t>(ptr_dim) * sizeof(float)
            );
        }

        // Coalesced contiguous 5-tap Conv1d(ptr_dim -> ptr_dim, k=5, pad=2) + SiLU
        for (int64_t p = 0; p < P; ++p) {
            const float* src5 = emb_pad + p * ptr_dim;
            float* dst1 = x1_pad + (p + 1) * ptr_dim;
            for (int64_t co = 0; co < ptr_dim; ++co) {
                const float acc = c1_b[co] + dot_f32(src5, c1_wt + co * k5_dim, k5_dim);
                dst1[co] = silu_f32(acc);
            }
        }

        // Coalesced contiguous 3-tap Residual Conv1d(k=3, pad=1) + SiLU -> RMSNorm -> safe_unit -> ptr_logits
        bool any_valid = false;
        float ptr_max = -1e30f;
        for (int64_t p = 0; p < P; ++p) {
            const float* src3 = x1_pad + p * ptr_dim;
            const float* res1 = x1_pad + (p + 1) * ptr_dim;
            for (int64_t co = 0; co < ptr_dim; ++co) {
                const float acc = c2_b[co] + dot_f32(src3, c2_wt + co * k3_dim, k3_dim);
                x2_p[co] = res1[co] + silu_f32(acc);
            }
            rms_norm_raw_f32(x2_p, pn_w, x2_p, ptr_dim, pn_eps);
            const float inv_kn = 1.0f / std::max(std::sqrt(dot_f32(x2_p, x2_p, ptr_dim)), 1e-6f);
            float lg = dot_f32(q_ptr, x2_p, ptr_dim) * inv_kn * ptr_scale;

            const int32_t tm1 = (p >= 1) ? tok_k[p - 1] : 0;
            const int32_t tm2 = (p >= 2) ? tok_k[p - 2] : 0;
            const int32_t tm3 = (p >= 3) ? tok_k[p - 3] : 0;
            const bool eq1_any = (tm1 == prev1) && (prev1 >= 3);
            const bool eq1 = mask_ws_eq1 ? (eq1_any && !p1_ws) : eq1_any;
            const bool eq2 = eq1_any && (tm2 == prev2) && (prev2 >= 3);
            const bool eq3 = eq2 && (tm3 == prev3) && (prev3 >= 3);
            lg += cont_scale * ((eq1 ? 1.0f : 0.0f) + (eq2 ? 1.5f : 0.0f) + (eq3 ? 2.0f : 0.0f));
            eq12_k[p] = (eq1 || eq2) ? 1 : 0;

            if (tok_k[p] > 0) {
                ptr_lg[p] = lg;
                any_valid = true;
                if (lg > ptr_max) ptr_max = lg;
            } else {
                ptr_lg[p] = -1e4f;
            }
        }
        if (!any_valid) ptr_max = 0.0f;

        float exp_ptr[32];
        float exp_sum = 0.0f;
        for (int64_t p = 0; p < P; ++p) {
            if (tok_k[p] > 0) {
                exp_ptr[p] = std::exp(clamp_f32(ptr_lg[p] - ptr_max, -60.0f, 20.0f));
                exp_sum += exp_ptr[p];
            } else {
                exp_ptr[p] = 0.0f;
            }
        }
        const float scale_kp = p_slot[k] / std::max(exp_sum, 1e-6f);
        for (int64_t p = 0; p < P; ++p) {
            const float w_kp = exp_ptr[p] * scale_kp;
            if (w_kp > 0.0f) {
                const int32_t tid = tok_k[p];
                cp_out[tid] += w_kp;
                if (eq12_k[p]) cont_mass += w_kp;
                if (has_mem_read) {
                    axpy_f32(me_out, te_w + static_cast<int64_t>(tid) * d_model, w_kp, d_model);
                }
            }
        }
    }

    float ptr_top1 = 0.0f;
    for (int64_t v = 0; v < vocab_size; ++v) {
        if (cp_out[v] > ptr_top1) ptr_top1 = cp_out[v];
    }
    float* ev5 = ev_feat_5.data_ptr<float>();
    ev5[0] = c_hit;
    ev5[1] = clamp_f32((s_max - s_null) / 8.0f, -2.0f, 2.0f);
    ev5[2] = ptr_top1;
    ev5[3] = clamp_f32(lex_max_acc, -1.0f, 1.0f);
    ev5[4] = cont_mass;

    return {copy_probs, c_hit_t, has_vis_t, ev_feat_5, mem_emb};
}

std::tuple<torch::Tensor, int64_t> denseptr_fuse_logits_cpu(
    torch::Tensor lm_logits,
    torch::Tensor copy_probs,
    torch::Tensor c_hit,
    torch::Tensor g_copy,
    torch::Tensor miss_logits,
    bool has_miss
) {
    const int64_t V = lm_logits.size(-1);
    auto out = torch::empty({1, V}, lm_logits.options());
    const float* lm = lm_logits.data_ptr<float>();
    const float* cp = copy_probs.data_ptr<float>();
    const float* ml = has_miss ? miss_logits.data_ptr<float>() : nullptr;
    float* dst = out.data_ptr<float>();

    float mx = -1e30f;
    for (int64_t v = 0; v < V; ++v) {
        const float lv = lm[v] + (has_miss ? ml[v] : 0.0f);
        dst[v] = lv;
        if (lv > mx) mx = lv;
    }
    float sum_e = 0.0f;
    for (int64_t v = 0; v < V; ++v) {
        sum_e += std::exp(dst[v] - mx);
    }
    const float lse = mx + std::log(sum_e);

    const float lam = clamp_f32(c_hit.data_ptr<float>()[0] * g_copy.data_ptr<float>()[0], 0.0f, 0.995f);
    const float log1m = std::log1p(-lam);

    int64_t best_v = 0;
    float best_val = -1e30f;
    for (int64_t v = 0; v < V; ++v) {
        const float base_log = (dst[v] - lse) + log1m;
        const float cpv = clamp_f32(cp[v], 0.0f, 1.0f);
        float ov = base_log;
        if (cpv > 0.0f && lam > 0.0f) {
            const float log_cp = std::log(std::max(lam * cpv, 1e-30f));
            const float hi = base_log > log_cp ? base_log : log_cp;
            const float lo = base_log > log_cp ? log_cp : base_log;
            ov = hi + std::log1p(std::exp(lo - hi));
        }
        dst[v] = ov;
        if (ov > best_val) {
            best_val = ov;
            best_v = v;
        }
    }
    return {out, best_v};
}

torch::Tensor rms_norm_cpu(torch::Tensor x, torch::Tensor w, double eps) {
    const int64_t D = x.size(-1);
    auto out = torch::empty_like(x);
    rms_norm_raw_f32(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), D, static_cast<float>(eps));
    return out;
}

torch::Tensor attnres_mix_cpu(
    torch::Tensor hist_buf,
    int64_t hist_len,
    torch::Tensor key_norm_w,
    double eps,
    torch::Tensor query_w
) {
    TORCH_CHECK(hist_len >= 1 && hist_len <= 32, "attnres_mix_cpu requires 1 <= hist_len <= 32");
    const int64_t D = hist_buf.size(2);
    auto out = torch::zeros({1, D}, hist_buf.options());
    const float* hb = hist_buf.data_ptr<float>();
    const float* knw = key_norm_w.data_ptr<float>();
    const float* qw = query_w.data_ptr<float>();
    const float eps_f = static_cast<float>(eps);

    thread_local std::vector<float> kn_tmp;
    if (static_cast<int64_t>(kn_tmp.size()) < D) {
        kn_tmp.resize(static_cast<size_t>(D));
    }
    float logits[32];
    float mx = -1e30f;
    for (int64_t k = 0; k < hist_len; ++k) {
        rms_norm_raw_f32(hb + k * D, knw, kn_tmp.data(), D, eps_f);
        const float lg = dot_f32(kn_tmp.data(), qw, D);
        logits[k] = lg;
        if (lg > mx) mx = lg;
    }
    float weights[32];
    float sum_w = 0.0f;
    for (int64_t k = 0; k < hist_len; ++k) {
        weights[k] = std::exp(logits[k] - mx);
        sum_w += weights[k];
    }
    const float inv_w = 1.0f / sum_w;
    float* dst = out.data_ptr<float>();
    for (int64_t k = 0; k < hist_len; ++k) {
        axpy_f32(dst, hb + k * D, weights[k] * inv_w, D);
    }
    return out;
}

inline float apply_act_mode(float v, int64_t act_mode) {
    if (act_mode == 1) return sigmoid_f32(v);
    if (act_mode == 2) return 2.0f * sigmoid_f32(v);
    if (act_mode == 3) return silu_f32(v);
    if (act_mode == 4) return std::tanh(v);
    if (act_mode == 5) return 8.0f * std::tanh(v * 0.125f);
    return v;
}

torch::Tensor linear_silu_linear_cpu(
    torch::Tensor x,
    torch::Tensor norm_w,
    double eps,
    torch::Tensor w1,
    torch::Tensor b1,
    torch::Tensor w2,
    torch::Tensor b2,
    int64_t act_mode
) {
    const int64_t in_dim = x.size(-1);
    const int64_t out1 = w1.size(0);
    const float* x_in = x.data_ptr<float>();
    thread_local std::vector<float> xn_buf;
    thread_local std::vector<float> h1_buf;
    if (norm_w.numel() > 0) {
        if (static_cast<int64_t>(xn_buf.size()) < in_dim) xn_buf.resize(static_cast<size_t>(in_dim));
        rms_norm_raw_f32(x_in, norm_w.data_ptr<float>(), xn_buf.data(), in_dim, static_cast<float>(eps));
        x_in = xn_buf.data();
    }
    const float* w1p = w1.data_ptr<float>();
    const float* b1p = (b1.numel() > 0) ? b1.data_ptr<float>() : nullptr;

    if (w2.numel() == 0) {
        auto out = torch::empty({1, out1}, x.options());
        float* dst = out.data_ptr<float>();
        for (int64_t j = 0; j < out1; ++j) {
            const float v = dot_f32(x_in, w1p + j * in_dim, in_dim) + (b1p ? b1p[j] : 0.0f);
            dst[j] = apply_act_mode(v, act_mode);
        }
        return out;
    }

    if (static_cast<int64_t>(h1_buf.size()) < out1) h1_buf.resize(static_cast<size_t>(out1));
    for (int64_t j = 0; j < out1; ++j) {
        const float v = dot_f32(x_in, w1p + j * in_dim, in_dim) + (b1p ? b1p[j] : 0.0f);
        h1_buf[j] = silu_f32(v);
    }
    const int64_t out2 = w2.size(0);
    auto out = torch::empty({1, out2}, x.options());
    float* dst = out.data_ptr<float>();
    const float* w2p = w2.data_ptr<float>();
    const float* b2p = (b2.numel() > 0) ? b2.data_ptr<float>() : nullptr;
    for (int64_t m = 0; m < out2; ++m) {
        const float v = dot_f32(h1_buf.data(), w2p + m * out1, out1) + (b2p ? b2p[m] : 0.0f);
        dst[m] = apply_act_mode(v, act_mode);
    }
    return out;
}

std::vector<torch::Tensor> enc_win8_step_cpu(
    int64_t tok_id,
    torch::Tensor tok_emb_w,
    torch::Tensor c_win8_ring,
    torch::Tensor enc_norm_in_w,
    double eps
) {
    TORCH_CHECK(tok_id >= 0 && tok_id < tok_emb_w.size(0), "enc_win8_step_cpu: tok_id out of range");
    const int64_t d_model = tok_emb_w.size(1);
    const int64_t d_char = c_win8_ring.size(2);
    const int64_t win_dim = 8 * d_char;
    auto e_tok = torch::empty({1, d_model}, tok_emb_w.options());
    auto win8 = torch::empty({1, win_dim}, tok_emb_w.options());
    auto c_norm = torch::empty({1, win_dim}, tok_emb_w.options());

    const float* emb_row = tok_emb_w.data_ptr<float>() + tok_id * d_model;
    std::memcpy(e_tok.data_ptr<float>(), emb_row, static_cast<size_t>(d_model) * sizeof(float));

    float* ring = c_win8_ring.data_ptr<float>();
    std::memmove(ring, ring + d_char, static_cast<size_t>(7 * d_char) * sizeof(float));
    std::memcpy(ring + 7 * d_char, emb_row, static_cast<size_t>(d_char) * sizeof(float));
    std::memcpy(win8.data_ptr<float>(), ring, static_cast<size_t>(win_dim) * sizeof(float));
    rms_norm_raw_f32(ring, enc_norm_in_w.data_ptr<float>(), c_norm.data_ptr<float>(), win_dim, static_cast<float>(eps));
    return {e_tok, win8, c_norm};
}

torch::Tensor dec_fuse_prep_cpu(
    torch::Tensor cur_z_bar,
    torch::Tensor dechunk_norm_w,
    double dechunk_eps,
    int64_t offset_id,
    torch::Tensor byte_offset_emb_w,
    torch::Tensor c_norm,
    torch::Tensor dec_fuse_norm_w,
    double dec_fuse_eps
) {
    TORCH_CHECK(offset_id >= 0 && offset_id < byte_offset_emb_w.size(0), "dec_fuse_prep_cpu: offset_id out of range");
    const int64_t d_model = cur_z_bar.size(-1);
    const int64_t c_dim = c_norm.size(-1);
    const int64_t cat_dim = d_model + c_dim;
    thread_local std::vector<float> cat_buf;
    if (static_cast<int64_t>(cat_buf.size()) < cat_dim) cat_buf.resize(static_cast<size_t>(cat_dim));

    rms_norm_raw_f32(
        cur_z_bar.data_ptr<float>(),
        dechunk_norm_w.data_ptr<float>(),
        cat_buf.data(),
        d_model,
        static_cast<float>(dechunk_eps)
    );
    const float* off_row = byte_offset_emb_w.data_ptr<float>() + offset_id * d_model;
    axpy_f32(cat_buf.data(), off_row, 1.0f, d_model);
    std::memcpy(cat_buf.data() + d_model, c_norm.data_ptr<float>(), static_cast<size_t>(c_dim) * sizeof(float));

    auto out = torch::empty({1, cat_dim}, cur_z_bar.options());
    rms_norm_raw_f32(
        cat_buf.data(),
        dec_fuse_norm_w.data_ptr<float>(),
        out.data_ptr<float>(),
        cat_dim,
        static_cast<float>(dec_fuse_eps)
    );
    return out;
}

std::vector<torch::Tensor> dp_prep_cpu(
    torch::Tensor h,
    torch::Tensor h_lex,
    torch::Tensor dp_norm_w,
    double dp_norm_eps,
    torch::Tensor lex_norm_w,
    double lex_norm_eps,
    double lex_logit_val,
    torch::Tensor running_z_sum,
    int64_t step_count_new,
    torch::Tensor ring_z,
    torch::Tensor wq,
    torch::Tensor bq,
    torch::Tensor wk,
    torch::Tensor bk,
    torch::Tensor qk_norm_w,
    double qk_norm_eps
) {
    const int64_t D = h.size(-1);
    auto x_t = torch::empty({1, D}, h.options());
    auto qc_n = torch::empty({1, D}, h.options());
    auto kc_n = torch::empty({1, D}, h.options());

    thread_local std::vector<float> xu, hln, hlu, zu, zc, qc, kc;
    if (static_cast<int64_t>(xu.size()) < D) {
        xu.resize(static_cast<size_t>(D));
        hln.resize(static_cast<size_t>(D));
        hlu.resize(static_cast<size_t>(D));
        zu.resize(static_cast<size_t>(D));
        zc.resize(static_cast<size_t>(D));
        qc.resize(static_cast<size_t>(D));
        kc.resize(static_cast<size_t>(D));
    }

    float* xp = x_t.data_ptr<float>();
    rms_norm_raw_f32(h.data_ptr<float>(), dp_norm_w.data_ptr<float>(), xp, D, static_cast<float>(dp_norm_eps));
    dp_safe_unit_raw_f32(xp, xu.data(), D);
    rms_norm_raw_f32(h_lex.data_ptr<float>(), lex_norm_w.data_ptr<float>(), hln.data(), D, static_cast<float>(lex_norm_eps));
    dp_safe_unit_raw_f32(hln.data(), hlu.data(), D);

    const float w_lex = sigmoid_f32(static_cast<float>(lex_logit_val));
    const float w_x = 1.0f - w_lex;
    for (int64_t d = 0; d < D; ++d) {
        zu[d] = w_lex * hlu[d] + w_x * xu[d];
    }
    dp_safe_unit_raw_f32(zu.data(), zu.data(), D);

    float* rsum = running_z_sum.data_ptr<float>();
    const float inv_denom = 1.0f / static_cast<float>(step_count_new + 2);
    for (int64_t d = 0; d < D; ++d) {
        rsum[d] += zu[d];
        zc[d] = zu[d] - rsum[d] * inv_denom;
    }

    float* rz = ring_z.data_ptr<float>();
    const float* r0 = rz;
    const float* r1 = rz + D;
    const float* r2 = rz + 2 * D;
    const float* wqp = wq.data_ptr<float>();
    const float* wkp = wk.data_ptr<float>();
    const float* bqp = (bq.numel() > 0) ? bq.data_ptr<float>() : nullptr;
    const float* bkp = (bk.numel() > 0) ? bk.data_ptr<float>() : nullptr;
    for (int64_t d = 0; d < D; ++d) {
        const float* wqd = wqp + d * 4;
        const float* wkd = wkp + d * 4;
        qc[d] = r0[d] * wqd[0] + r1[d] * wqd[1] + r2[d] * wqd[2] + zc[d] * wqd[3] + (bqp ? bqp[d] : 0.0f);
        kc[d] = r0[d] * wkd[0] + r1[d] * wkd[1] + r2[d] * wkd[2] + zc[d] * wkd[3] + (bkp ? bkp[d] : 0.0f);
    }
    std::memmove(rz, rz + D, static_cast<size_t>(2 * D) * sizeof(float));
    std::memcpy(rz + 2 * D, zc.data(), static_cast<size_t>(D) * sizeof(float));

    const float* qkn = qk_norm_w.data_ptr<float>();
    const float qke = static_cast<float>(qk_norm_eps);
    rms_norm_raw_f32(qc.data(), qkn, qc_n.data_ptr<float>(), D, qke);
    rms_norm_raw_f32(kc.data(), qkn, kc_n.data_ptr<float>(), D, qke);
    return {x_t, qc_n, kc_n};
}

std::tuple<torch::Tensor, double> dp_step_fused_cpu(
    torch::Tensor S_mat,
    torch::Tensor q_raw,
    torch::Tensor k_raw,
    torch::Tensor v_t,
    torch::Tensor beta_raw,
    torch::Tensor alpha_raw,
    torch::Tensor out_norm_w,
    double out_norm_eps,
    torch::Tensor g_out_t
) {
    const int64_t H = S_mat.size(0);
    const int64_t D = S_mat.size(1);
    TORCH_CHECK(D > 0 && D <= 64, "dp_step_fused_cpu requires 1 <= D <= 64");
    const int64_t total_dim = H * D;
    const int64_t N_H = beta_raw.numel() / H;
    const float inv_d = 1.0f / static_cast<float>(D);
    const float inv_nh = 1.0f / static_cast<float>(N_H);

    auto out_t = torch::empty({1, total_dim}, S_mat.options());
    float* S_base = S_mat.data_ptr<float>();
    const float* q_p = q_raw.data_ptr<float>();
    const float* k_p = k_raw.data_ptr<float>();
    const float* v_p = v_t.data_ptr<float>();
    const float* b_p = beta_raw.data_ptr<float>();
    const float* a_p = alpha_raw.data_ptr<float>();
    float* out_p = out_t.data_ptr<float>();

    alignas(64) float q_u[64];
    alignas(64) float k_u[64];
    alignas(64) float a_sig[64];
    alignas(64) float r_buf[64];

    float u_sum_heads = 0.0f;
    for (int64_t h = 0; h < H; ++h) {
        float* S_h = S_base + h * D * D;
        const float* ah_raw = a_p + h * D;
        for (int64_t d = 0; d < D; ++d) {
            a_sig[d] = sigmoid_f32(ah_raw[d]);
        }
        for (int64_t row = 0; row < D; ++row) {
            mul_inplace_f32(S_h + row * D, a_sig, D);
        }

        float u_acc = 0.0f;
        for (int64_t j = 0; j < N_H; ++j) {
            const float* kj_raw = k_p + (h * N_H + j) * D;
            const float* vj = v_p + (h * N_H + j) * D;
            const float bj = 2.0f * sigmoid_f32(b_p[h * N_H + j]);
            dp_safe_unit_raw_f32(kj_raw, k_u, D);
            const float sv = 1.0f / std::sqrt(1.0f + dot_f32(vj, vj, D) * inv_d);
            float r_sq = 0.0f;
            for (int64_t row = 0; row < D; ++row) {
                const float p_r = dot_f32(S_h + row * D, k_u, D);
                const float r_r = vj[row] * sv - p_r;
                r_buf[row] = r_r;
                r_sq += r_r * r_r;
            }
            u_acc += std::sqrt(r_sq * inv_d + 1e-8f);
            for (int64_t row = 0; row < D; ++row) {
                axpy_f32(S_h + row * D, k_u, bj * r_buf[row], D);
            }
        }
        const float u_h = std::min(u_acc * inv_nh, 1.5f);
        u_sum_heads += u_h;

        dp_safe_unit_raw_f32(q_p + h * D, q_u, D);
        float* o_h = out_p + h * D;
        for (int64_t row = 0; row < D; ++row) {
            o_h[row] = dot_f32(S_h + row * D, q_u, D);
        }
    }

    rms_norm_raw_f32(out_p, out_norm_w.data_ptr<float>(), out_p, total_dim, static_cast<float>(out_norm_eps));
    mul_inplace_f32(out_p, g_out_t.data_ptr<float>(), total_dim);
    return {out_t, static_cast<double>(u_sum_heads / static_cast<float>(H))};
}

// =========================================================================
// Phase S-Infer v2: Persistent SpinThreadPool + Fused AVX-512F 2-bit T-MAC
// =========================================================================

namespace {

inline void cpu_pause_hint() {
#if defined(__AVX512F__) || defined(__AVX2__) || defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#endif
}

struct SpinThreadPool {
    static constexpr int MAX_WORKERS = 8;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> active_workers{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> stop{false};
    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;
    std::atomic<int> sleeping{0};

    std::function<void(int, int)> task_fn;
    int total_threads = 1;

    SpinThreadPool() = default;

    ~SpinThreadPool() {
        stop.store(true, std::memory_order_release);
        gen.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        for (auto& t : workers) {
            if (t.joinable()) t.detach();
        }
    }

    void ensure_workers(int need_bg) {
        if (static_cast<int>(workers.size()) >= need_bg) return;
        std::lock_guard<std::mutex> lk(sleep_mtx);
        const uint64_t init_gen = gen.load(std::memory_order_acquire);
        while (static_cast<int>(workers.size()) < need_bg) {
            int wid = static_cast<int>(workers.size()) + 1;
            workers.emplace_back([this, wid, init_gen]() { this->worker_loop(wid, init_gen); });
        }
    }

    void worker_loop(int wid, uint64_t last_gen) {
        while (true) {
            int spins = 0;
            uint64_t cur = gen.load(std::memory_order_acquire);
            while (cur == last_gen) {
                if (spins < 4000) {
                    cpu_pause_hint();
                    ++spins;
                } else {
                    std::unique_lock<std::mutex> lk(sleep_mtx);
                    sleeping.fetch_add(1, std::memory_order_relaxed);
                    sleep_cv.wait(lk, [&]() {
                        return gen.load(std::memory_order_acquire) != last_gen ||
                               stop.load(std::memory_order_acquire);
                    });
                    sleeping.fetch_sub(1, std::memory_order_relaxed);
                }
                cur = gen.load(std::memory_order_acquire);
                if (stop.load(std::memory_order_acquire)) return;
            }
            last_gen = cur;
            if (stop.load(std::memory_order_acquire)) return;
            int n_act = active_workers.load(std::memory_order_relaxed);
            if (wid < n_act) {
                task_fn(wid, n_act);
                done_count.fetch_add(1, std::memory_order_release);
            }
        }
    }

    template <typename Fn>
    void run_parallel(int nt, Fn&& fn) {
        int clamped = std::min(nt, MAX_WORKERS);
        if (clamped <= 1) {
            fn(0, 1);
            return;
        }
        ensure_workers(clamped - 1);
        task_fn = std::forward<Fn>(fn);
        active_workers.store(clamped, std::memory_order_relaxed);
        done_count.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
        // Main thread runs slice 0
        task_fn(0, clamped);
        const int expect = clamped - 1;
        while (done_count.load(std::memory_order_acquire) < expect) {
            cpu_pause_hint();
        }
    }
};

SpinThreadPool& get_spin_pool() {
    static SpinThreadPool pool;
    return pool;
}

inline void build_lut9_pair_f32(const float* xp, float* lut01, float* lut23) {
    const float x0 = xp[0];
    const float x1 = xp[1];
    const float x2 = xp[2];
    const float x3 = xp[3];

    lut01[0] = -x1 - x0;
    lut01[1] = -x1;
    lut01[2] = -x1 + x0;
    lut01[3] = -x0;
    lut01[4] = 0.0f;
    lut01[5] = x0;
    lut01[6] = x1 - x0;
    lut01[7] = x1;
    lut01[8] = x1 + x0;

    lut23[0] = -x3 - x2;
    lut23[1] = -x3;
    lut23[2] = -x3 + x2;
    lut23[3] = -x2;
    lut23[4] = 0.0f;
    lut23[5] = x2;
    lut23[6] = x3 - x2;
    lut23[7] = x3;
    lut23[8] = x3 + x2;
}

inline void build_tmac_luts_f32(const float* xm, int64_t in_features, int64_t k_bytes, float* lut_buf) {
    const int64_t full_bytes = in_features / 4;
    for (int64_t b = 0; b < full_bytes; ++b) {
        float* dst = lut_buf + b * 32;
        build_lut9_pair_f32(xm + b * 4, dst, dst + 16);
    }
    if (full_bytes < k_bytes) {
        float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t r = full_bytes * 4; r < in_features; ++r) {
            tail[r - full_bytes * 4] = xm[r];
        }
        float* dst = lut_buf + full_bytes * 32;
        build_lut9_pair_f32(tail, dst, dst + 16);
        for (int64_t b = full_bytes + 1; b < k_bytes; ++b) {
            std::memset(lut_buf + b * 32, 0, 32 * sizeof(float));
        }
    }
}

#if defined(__AVX512F__)
inline void tmac_4blocks64_aligned_avx512(
    const uint8_t* p0,
    const uint8_t* p1,
    const uint8_t* p2,
    const uint8_t* p3,
    const float* s0,
    const float* s1,
    const float* s2,
    const float* s3,
    const float* lut_buf,
    int64_t g32,
    float* out64
) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    for (int64_t g = 0; g < g32; ++g) {
        const float* lb = lut_buf + (g * 8) * 32;
        __m512 g0 = _mm512_setzero_ps();
        __m512 g1 = _mm512_setzero_ps();
        __m512 g2 = _mm512_setzero_ps();
        __m512 g3 = _mm512_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const __m512 z01 = _mm512_loadu_ps(lb + j * 32);
            const __m512 z23 = _mm512_loadu_ps(lb + j * 32 + 16);

            const __m128i c0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + j * 16));
            g0 = _mm512_add_ps(g0, _mm512_add_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c0, mask_lo)), z01),
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c0, 4), mask_lo)), z23)));

            const __m128i c1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + j * 16));
            g1 = _mm512_add_ps(g1, _mm512_add_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c1, mask_lo)), z01),
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c1, 4), mask_lo)), z23)));

            const __m128i c2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + j * 16));
            g2 = _mm512_add_ps(g2, _mm512_add_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c2, mask_lo)), z01),
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c2, 4), mask_lo)), z23)));

            const __m128i c3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + j * 16));
            g3 = _mm512_add_ps(g3, _mm512_add_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c3, mask_lo)), z01),
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c3, 4), mask_lo)), z23)));
        }
        acc0 = _mm512_fmadd_ps(g0, _mm512_loadu_ps(s0 + g * 16), acc0);
        acc1 = _mm512_fmadd_ps(g1, _mm512_loadu_ps(s1 + g * 16), acc1);
        acc2 = _mm512_fmadd_ps(g2, _mm512_loadu_ps(s2 + g * 16), acc2);
        acc3 = _mm512_fmadd_ps(g3, _mm512_loadu_ps(s3 + g * 16), acc3);
        p0 += 128; p1 += 128; p2 += 128; p3 += 128;
    }
    _mm512_storeu_ps(out64, acc0);
    _mm512_storeu_ps(out64 + 16, acc1);
    _mm512_storeu_ps(out64 + 32, acc2);
    _mm512_storeu_ps(out64 + 48, acc3);
}

inline void tmac_1block16_aligned_avx512(
    const uint8_t* blk_p,
    const float* blk_sc,
    const float* lut_buf,
    int64_t g32,
    float* out16
) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    for (int64_t g = 0; g < g32; ++g) {
        const float* lb = lut_buf + (g * 8) * 32;
        __m512 gsum = _mm512_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_p + j * 16));
            const __m512 z01 = _mm512_loadu_ps(lb + j * 32);
            const __m512 z23 = _mm512_loadu_ps(lb + j * 32 + 16);
            gsum = _mm512_add_ps(gsum, _mm512_add_ps(
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c8, mask_lo)), z01),
                _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c8, 4), mask_lo)), z23)));
        }
        acc = _mm512_fmadd_ps(gsum, _mm512_loadu_ps(blk_sc + g * 16), acc);
        blk_p += 128;
    }
    _mm512_storeu_ps(out16, acc);
}

inline void tmac_1block16_unaligned_avx512(
    const uint8_t* blk_p,
    const float* blk_bsc,
    const float* lut_buf,
    int64_t k_bytes,
    float* out16
) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    for (int64_t b = 0; b < k_bytes; ++b) {
        const float* lb = lut_buf + b * 32;
        const __m128i c8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk_p + b * 16));
        const __m512 v = _mm512_add_ps(
            _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(c8, mask_lo)), _mm512_loadu_ps(lb)),
            _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(c8, 4), mask_lo)), _mm512_loadu_ps(lb + 16)));
        acc = _mm512_fmadd_ps(v, _mm512_loadu_ps(blk_bsc + b * 16), acc);
    }
    _mm512_storeu_ps(out16, acc);
}
#endif

inline void tmac_1block16_scalar(
    const uint8_t* blk_p,
    const float* blk_sc,
    const float* lut_buf,
    int64_t k_bytes,
    int64_t g32,
    bool row_aligned,
    float* out16
) {
    float acc[16] = {};
    if (row_aligned) {
        for (int64_t g = 0; g < g32; ++g) {
            const float* lb = lut_buf + (g * 8) * 32;
            float gs[16] = {};
            for (int j = 0; j < 8; ++j) {
                const uint8_t* cp = blk_p + (g * 8 + j) * 16;
                const float* l01 = lb + j * 32;
                const float* l23 = l01 + 16;
                for (int r = 0; r < 16; ++r) {
                    const uint8_t c = cp[r];
                    gs[r] += l01[c & 0x0Fu] + l23[c >> 4];
                }
            }
            const float* sp = blk_sc + g * 16;
            for (int r = 0; r < 16; ++r) acc[r] += gs[r] * sp[r];
        }
    } else {
        for (int64_t b = 0; b < k_bytes; ++b) {
            const uint8_t* cp = blk_p + b * 16;
            const float* sp = blk_sc + b * 16;
            const float* l01 = lut_buf + b * 32;
            const float* l23 = l01 + 16;
            for (int r = 0; r < 16; ++r) {
                const uint8_t c = cp[r];
                acc[r] += (l01[c & 0x0Fu] + l23[c >> 4]) * sp[r];
            }
        }
    }
    std::memcpy(out16, acc, 16 * sizeof(float));
}

inline void tmac_gemv_raw_impl(
    const float* x_ptr,
    const uint8_t* p_blk,
    const float* sc_blk,
    const float* bias_ptr,
    float* out_ptr,
    const float* res_ptr,
    int64_t out_features,
    int64_t in_features,
    int64_t k_bytes,
    bool row_aligned,
    bool has_bias
) {
    thread_local std::vector<float> lut_buf;
    if (static_cast<int64_t>(lut_buf.size()) < k_bytes * 32) {
        lut_buf.resize(static_cast<size_t>(k_bytes * 32), 0.0f);
    }
    build_tmac_luts_f32(x_ptr, in_features, k_bytes, lut_buf.data());
    const float* lb_data = lut_buf.data();

    const int64_t n_blk = (out_features + 15) / 16;
    const int64_t g32 = row_aligned ? (in_features / 32) : 0;
    const int64_t p_blk_stride = k_bytes * 16;
    const int64_t sc_blk_stride = (row_aligned ? g32 : k_bytes) * 16;

    const int nt_avail = std::max(1, at::get_num_threads());
    const int64_t work = out_features * in_features;
    int nt = (nt_avail > 1 && work >= 131072 && n_blk >= 16) ? std::min(nt_avail, 6) : 1;

    auto run_range = [&](int tid, int n_threads) {
        const int64_t b0 = (n_blk * tid) / n_threads;
        const int64_t b1 = (n_blk * (tid + 1)) / n_threads;
        int64_t bi = b0;
#if defined(__AVX512F__)
        if (row_aligned) {
            for (; bi + 4 <= b1; bi += 4) {
                const int64_t o_base = bi * 16;
                if (o_base + 64 <= out_features) {
                    tmac_4blocks64_aligned_avx512(
                        p_blk + (bi + 0) * p_blk_stride,
                        p_blk + (bi + 1) * p_blk_stride,
                        p_blk + (bi + 2) * p_blk_stride,
                        p_blk + (bi + 3) * p_blk_stride,
                        sc_blk + (bi + 0) * sc_blk_stride,
                        sc_blk + (bi + 1) * sc_blk_stride,
                        sc_blk + (bi + 2) * sc_blk_stride,
                        sc_blk + (bi + 3) * sc_blk_stride,
                        lb_data,
                        g32,
                        out_ptr + o_base
                    );
                    if (has_bias) {
                        for (int64_t r = 0; r < 64; ++r) out_ptr[o_base + r] += bias_ptr[o_base + r];
                    }
                    if (res_ptr != nullptr) {
                        for (int64_t r = 0; r < 64; ++r) out_ptr[o_base + r] += res_ptr[o_base + r];
                    }
                } else {
                    break;
                }
            }
        }
#endif
        alignas(64) float tmp16[16];
        for (; bi < b1; ++bi) {
            const int64_t o_base = bi * 16;
            const int64_t rem = std::min<int64_t>(16, out_features - o_base);
            float* dst = (rem == 16 && !has_bias && res_ptr == nullptr) ? (out_ptr + o_base) : tmp16;
#if defined(__AVX512F__)
            if (row_aligned) {
                tmac_1block16_aligned_avx512(
                    p_blk + bi * p_blk_stride, sc_blk + bi * sc_blk_stride, lb_data, g32, dst
                );
            } else {
                tmac_1block16_unaligned_avx512(
                    p_blk + bi * p_blk_stride, sc_blk + bi * sc_blk_stride, lb_data, k_bytes, dst
                );
            }
#else
            tmac_1block16_scalar(
                p_blk + bi * p_blk_stride, sc_blk + bi * sc_blk_stride, lb_data, k_bytes, g32, row_aligned, dst
            );
#endif
            if (dst == tmp16) {
                for (int64_t r = 0; r < rem; ++r) {
                    float v = tmp16[r];
                    if (has_bias) v += bias_ptr[o_base + r];
                    if (res_ptr != nullptr) v += res_ptr[o_base + r];
                    out_ptr[o_base + r] = v;
                }
            }
        }
    };

    if (nt > 1) {
        get_spin_pool().run_parallel(nt, run_range);
    } else {
        run_range(0, 1);
    }
}

}  // namespace

torch::Tensor tmac_gemv_fast_cpu(
    torch::Tensor x,
    torch::Tensor p_blk,
    torch::Tensor sc_blk,
    torch::Tensor bias_f32,
    int64_t out_features,
    int64_t in_features,
    int64_t k_bytes,
    bool row_aligned,
    bool has_bias,
    torch::Tensor res_opt
) {
    auto out = torch::empty({1, out_features}, x.options().dtype(torch::kFloat32));
    const float* res_p = res_opt.numel() == out_features ? res_opt.data_ptr<float>() : nullptr;
    const float* b_p = has_bias ? bias_f32.data_ptr<float>() : nullptr;
    tmac_gemv_raw_impl(
        x.data_ptr<float>(),
        p_blk.data_ptr<uint8_t>(),
        sc_blk.data_ptr<float>(),
        b_p,
        out.data_ptr<float>(),
        res_p,
        out_features,
        in_features,
        k_bytes,
        row_aligned,
        has_bias
    );
    return out;
}

torch::Tensor tmac_swiglu_res_cpu(
    torch::Tensor h_in,
    torch::Tensor norm_w,
    double norm_eps,
    torch::Tensor p_gu,
    torch::Tensor sc_gu,
    torch::Tensor b_gu,
    bool has_b_gu,
    torch::Tensor p_dn,
    torch::Tensor sc_dn,
    torch::Tensor b_dn,
    bool has_b_dn,
    int64_t d_ff,
    int64_t d_model,
    int64_t k_gu,
    int64_t k_dn
) {
    thread_local std::vector<float> buf_xn;
    thread_local std::vector<float> buf_gu;
    thread_local std::vector<float> buf_mid;
    if (static_cast<int64_t>(buf_xn.size()) < d_model) buf_xn.resize(static_cast<size_t>(d_model));
    if (static_cast<int64_t>(buf_gu.size()) < 2 * d_ff) buf_gu.resize(static_cast<size_t>(2 * d_ff));
    if (static_cast<int64_t>(buf_mid.size()) < d_ff) buf_mid.resize(static_cast<size_t>(d_ff));

    const float* h_p = h_in.data_ptr<float>();
    rms_norm_raw_f32(h_p, norm_w.data_ptr<float>(), buf_xn.data(), d_model, static_cast<float>(norm_eps));

    tmac_gemv_raw_impl(
        buf_xn.data(),
        p_gu.data_ptr<uint8_t>(),
        sc_gu.data_ptr<float>(),
        has_b_gu ? b_gu.data_ptr<float>() : nullptr,
        buf_gu.data(),
        nullptr,
        2 * d_ff,
        d_model,
        k_gu,
        true,
        has_b_gu
    );

    const float* gp = buf_gu.data();
    const float* up = buf_gu.data() + d_ff;
    float* mp = buf_mid.data();
    for (int64_t i = 0; i < d_ff; ++i) {
        const float g = gp[i];
        mp[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }

    auto out = torch::empty({1, d_model}, h_in.options().dtype(torch::kFloat32));
    tmac_gemv_raw_impl(
        mp,
        p_dn.data_ptr<uint8_t>(),
        sc_dn.data_ptr<float>(),
        has_b_dn ? b_dn.data_ptr<float>() : nullptr,
        out.data_ptr<float>(),
        h_p,
        d_model,
        d_ff,
        k_dn,
        true,
        has_b_dn
    );
    return out;
}

torch::Tensor attnres_push_mix_cpu(
    torch::Tensor h_new,
    torch::Tensor hist_buf,
    torch::Tensor hist_norm_buf,
    int64_t k_len,
    torch::Tensor key_norm_w,
    double eps,
    torch::Tensor query_w,
    bool do_mix
) {
    const int64_t D = h_new.size(1);
    const float* hp = h_new.data_ptr<float>();
    float* hb = hist_buf.data_ptr<float>();
    float* hnb = hist_norm_buf.data_ptr<float>();

    float* dst_h = hb + (k_len - 1) * D;
    float* dst_hn = hnb + (k_len - 1) * D;
    std::memcpy(dst_h, hp, static_cast<size_t>(D) * sizeof(float));
    const float inv_rms = 1.0f / std::sqrt(dot_f32(hp, hp, D) / static_cast<float>(D) + static_cast<float>(eps));
    for (int64_t i = 0; i < D; ++i) dst_hn[i] = hp[i] * inv_rms;

    if (!do_mix || k_len < 2) {
        return h_new;
    }

    thread_local std::vector<float> q_eff;
    if (static_cast<int64_t>(q_eff.size()) < D) q_eff.resize(static_cast<size_t>(D));
    const float* kw = key_norm_w.data_ptr<float>();
    const float* qw = query_w.data_ptr<float>();
    for (int64_t i = 0; i < D; ++i) q_eff[i] = kw[i] * qw[i];

    float logits[32];
    float lmax = -1e30f;
    for (int64_t k = 0; k < k_len; ++k) {
        const float lk = dot_f32(hnb + k * D, q_eff.data(), D);
        logits[k] = lk;
        if (lk > lmax) lmax = lk;
    }
    float wsum = 0.0f;
    float ws[32];
    for (int64_t k = 0; k < k_len; ++k) {
        ws[k] = std::exp(logits[k] - lmax);
        wsum += ws[k];
    }
    const float inv_w = 1.0f / std::max(wsum, 1e-12f);

    auto out = torch::zeros({1, D}, h_new.options().dtype(torch::kFloat32));
    float* op = out.data_ptr<float>();
    for (int64_t k = 0; k < k_len; ++k) {
        axpy_f32(op, hb + k * D, ws[k] * inv_w, D);
    }
    return out;
}

std::tuple<torch::Tensor, double> dp_layer_tmac_step_cpu(
    torch::Tensor h,
    torch::Tensor h_lex,
    torch::Tensor dp_norm_w,
    double dp_norm_eps,
    torch::Tensor lex_norm_w,
    double lex_norm_eps,
    double lex_logit_val,
    torch::Tensor running_z_sum,
    int64_t step_count_new,
    torch::Tensor ring_z,
    torch::Tensor wq,
    torch::Tensor bq,
    torch::Tensor wk,
    torch::Tensor bk,
    torch::Tensor qk_norm_w,
    double qk_norm_eps,
    torch::Tensor q_p, torch::Tensor q_sc, torch::Tensor q_b, bool q_hb, int64_t q_kb,
    torch::Tensor k_p, torch::Tensor k_sc, torch::Tensor k_b, bool k_hb, int64_t k_kb,
    torch::Tensor v_p, torch::Tensor v_sc, torch::Tensor v_b, bool v_hb, int64_t v_kb,
    torch::Tensor a_w1, torch::Tensor a_b1, torch::Tensor a_w2, torch::Tensor a_b2,
    torch::Tensor b_w, torch::Tensor b_b,
    torch::Tensor g_w1, torch::Tensor g_b1, torch::Tensor g_w2, torch::Tensor g_b2,
    torch::Tensor S_mat,
    torch::Tensor out_norm_w,
    double out_norm_eps,
    torch::Tensor o_p, torch::Tensor o_sc, torch::Tensor o_b, bool o_hb, int64_t o_kb
) {
    const int64_t D_mod = h.size(1);
    const int64_t H = S_mat.size(0);
    const int64_t D_h = S_mat.size(1);
    const int64_t tot_dim = H * D_h;
    const int64_t N_H = b_w.size(0) / H;

    thread_local std::vector<float> x_t, qc_n, kc_n, hl_n, z_u, zc, qc, kc;
    thread_local std::vector<float> q_raw, k_raw, v_t, a_raw, b_raw, g_out, out_gated;
    thread_local std::vector<float> tmp_a, tmp_g;

    auto ensure_sz = [](std::vector<float>& v, int64_t n) {
        if (static_cast<int64_t>(v.size()) < n) v.resize(static_cast<size_t>(n));
    };
    ensure_sz(x_t, D_mod); ensure_sz(qc_n, D_mod); ensure_sz(kc_n, D_mod);
    ensure_sz(hl_n, D_mod); ensure_sz(z_u, D_mod); ensure_sz(zc, D_mod);
    ensure_sz(qc, D_mod); ensure_sz(kc, D_mod);
    ensure_sz(q_raw, tot_dim); ensure_sz(k_raw, tot_dim * N_H); ensure_sz(v_t, tot_dim * N_H);
    ensure_sz(a_raw, tot_dim); ensure_sz(b_raw, H * N_H); ensure_sz(g_out, tot_dim);
    ensure_sz(out_gated, tot_dim);
    ensure_sz(tmp_a, a_w1.size(0)); ensure_sz(tmp_g, g_w1.size(0));

    // 1. dp_prep inline
    const float* hp = h.data_ptr<float>();
    rms_norm_raw_f32(hp, dp_norm_w.data_ptr<float>(), x_t.data(), D_mod, static_cast<float>(dp_norm_eps));
    const float x_inv = 1.0f / std::max(std::sqrt(dot_f32(x_t.data(), x_t.data(), D_mod) + 1e-12f), 1e-6f);
    rms_norm_raw_f32(h_lex.data_ptr<float>(), lex_norm_w.data_ptr<float>(), hl_n.data(), D_mod, static_cast<float>(lex_norm_eps));
    const float hl_inv = 1.0f / std::max(std::sqrt(dot_f32(hl_n.data(), hl_n.data(), D_mod) + 1e-12f), 1e-6f);
    const float w_lex = 1.0f / (1.0f + std::exp(-static_cast<float>(lex_logit_val)));
    const float c_hl = w_lex * hl_inv;
    const float c_x = (1.0f - w_lex) * x_inv;
    for (int64_t i = 0; i < D_mod; ++i) z_u[i] = c_hl * hl_n[i] + c_x * x_t[i];
    const float z_inv = 1.0f / std::max(std::sqrt(dot_f32(z_u.data(), z_u.data(), D_mod) + 1e-12f), 1e-6f);
    float* rsp = running_z_sum.data_ptr<float>();
    const float inv_denom = 1.0f / static_cast<float>(step_count_new + 2);
    for (int64_t i = 0; i < D_mod; ++i) {
        const float zu = z_u[i] * z_inv;
        rsp[i] += zu;
        zc[i] = zu - rsp[i] * inv_denom;
    }

    float* rzp = ring_z.data_ptr<float>();
    float* r0 = rzp; float* r1 = rzp + D_mod; float* r2 = rzp + 2 * D_mod;
    const float* wqp = wq.data_ptr<float>();
    const float* wkp = wk.data_ptr<float>();
    const float* bqp = bq.numel() == D_mod ? bq.data_ptr<float>() : nullptr;
    const float* bkp = bk.numel() == D_mod ? bk.data_ptr<float>() : nullptr;
    for (int64_t i = 0; i < D_mod; ++i) {
        const float a0 = r0[i], a1 = r1[i], a2 = r2[i], a3 = zc[i];
        const float* cq = wqp + i * 4;
        const float* ck = wkp + i * 4;
        qc[i] = a0 * cq[0] + a1 * cq[1] + a2 * cq[2] + a3 * cq[3] + (bqp ? bqp[i] : 0.0f);
        kc[i] = a0 * ck[0] + a1 * ck[1] + a2 * ck[2] + a3 * ck[3] + (bkp ? bkp[i] : 0.0f);
        r0[i] = a1; r1[i] = a2; r2[i] = a3;
    }
    const float* qkn = qk_norm_w.data_ptr<float>();
    rms_norm_raw_f32(qc.data(), qkn, qc_n.data(), D_mod, static_cast<float>(qk_norm_eps));
    rms_norm_raw_f32(kc.data(), qkn, kc_n.data(), D_mod, static_cast<float>(qk_norm_eps));

    // 2. T-MAC q_proj, k_proj, v_proj
    tmac_gemv_raw_impl(qc_n.data(), q_p.data_ptr<uint8_t>(), q_sc.data_ptr<float>(), q_hb ? q_b.data_ptr<float>() : nullptr, q_raw.data(), nullptr, tot_dim, D_mod, q_kb, true, q_hb);
    tmac_gemv_raw_impl(kc_n.data(), k_p.data_ptr<uint8_t>(), k_sc.data_ptr<float>(), k_hb ? k_b.data_ptr<float>() : nullptr, k_raw.data(), nullptr, tot_dim * N_H, D_mod, k_kb, true, k_hb);
    tmac_gemv_raw_impl(x_t.data(), v_p.data_ptr<uint8_t>(), v_sc.data_ptr<float>(), v_hb ? v_b.data_ptr<float>() : nullptr, v_t.data(), nullptr, tot_dim * N_H, D_mod, v_kb, true, v_hb);

    // 3. Small FP32 MLPs: alpha, beta, g_out
    {
        const int64_t ra = a_w1.size(0);
        const float* aw1 = a_w1.data_ptr<float>();
        const float* ab1 = a_b1.numel() == ra ? a_b1.data_ptr<float>() : nullptr;
        for (int64_t r = 0; r < ra; ++r) {
            float v = dot_f32(aw1 + r * D_mod, x_t.data(), D_mod) + (ab1 ? ab1[r] : 0.0f);
            tmp_a[r] = v / (1.0f + std::exp(-v));
        }
        const float* aw2 = a_w2.data_ptr<float>();
        const float* ab2 = a_b2.numel() == tot_dim ? a_b2.data_ptr<float>() : nullptr;
        for (int64_t r = 0; r < tot_dim; ++r) {
            a_raw[r] = dot_f32(aw2 + r * ra, tmp_a.data(), ra) + (ab2 ? ab2[r] : 0.0f);
        }
    }
    {
        const int64_t nb = H * N_H;
        const float* bw = b_w.data_ptr<float>();
        const float* bb = b_b.numel() == nb ? b_b.data_ptr<float>() : nullptr;
        for (int64_t r = 0; r < nb; ++r) {
            b_raw[r] = dot_f32(bw + r * D_mod, x_t.data(), D_mod) + (bb ? bb[r] : 0.0f);
        }
    }
    {
        const int64_t rg = g_w1.size(0);
        const float* gw1 = g_w1.data_ptr<float>();
        const float* gb1 = g_b1.numel() == rg ? g_b1.data_ptr<float>() : nullptr;
        for (int64_t r = 0; r < rg; ++r) {
            float v = dot_f32(gw1 + r * D_mod, x_t.data(), D_mod) + (gb1 ? gb1[r] : 0.0f);
            tmp_g[r] = v / (1.0f + std::exp(-v));
        }
        const float* gw2 = g_w2.data_ptr<float>();
        const float* gb2 = g_b2.numel() == tot_dim ? g_b2.data_ptr<float>() : nullptr;
        for (int64_t r = 0; r < tot_dim; ++r) {
            float v = dot_f32(gw2 + r * rg, tmp_g.data(), rg) + (gb2 ? gb2[r] : 0.0f);
            g_out[r] = 1.0f / (1.0f + std::exp(-v));
        }
    }

    // 4. In-place L1-resident DeltaProduct Householder scan
    float* S_base = S_mat.data_ptr<float>();
    const float inv_D = 1.0f / static_cast<float>(D_h);
    const float inv_nh = 1.0f / static_cast<float>(N_H);
    float u_sum_heads = 0.0f;
    alignas(64) float q_u[64], k_u[64], r_buf[64], a_sig[64];
    for (int64_t bh = 0; bh < H; ++bh) {
        float* S = S_base + bh * D_h * D_h;
        const float* qr = q_raw.data() + bh * D_h;
        const float* ar = a_raw.data() + bh * D_h;
        for (int64_t c = 0; c < D_h; ++c) a_sig[c] = 1.0f / (1.0f + std::exp(-ar[c]));
        for (int64_t row = 0; row < D_h; ++row) mul_inplace_f32(S + row * D_h, a_sig, D_h);

        float u_acc = 0.0f;
        for (int64_t j = 0; j < N_H; ++j) {
            const float* kr = k_raw.data() + (bh * N_H + j) * D_h;
            const float kn = 1.0f / std::max(std::sqrt(dot_f32(kr, kr, D_h) + 1e-12f), 1e-6f);
            for (int64_t c = 0; c < D_h; ++c) k_u[c] = kr[c] * kn;
            const float* vj = v_t.data() + (bh * N_H + j) * D_h;
            const float bj = 2.0f / (1.0f + std::exp(-b_raw[bh * N_H + j]));
            const float sv = 1.0f / std::sqrt(1.0f + dot_f32(vj, vj, D_h) * inv_D);
            float r_sq = 0.0f;
            for (int64_t row = 0; row < D_h; ++row) {
                const float r_i = vj[row] * sv - dot_f32(S + row * D_h, k_u, D_h);
                r_buf[row] = r_i;
                r_sq += r_i * r_i;
            }
            u_acc += std::sqrt(r_sq * inv_D + 1e-8f);
            for (int64_t row = 0; row < D_h; ++row) {
                axpy_f32(S + row * D_h, k_u, bj * r_buf[row], D_h);
            }
        }
        const float qn = 1.0f / std::max(std::sqrt(dot_f32(qr, qr, D_h) + 1e-12f), 1e-6f);
        for (int64_t c = 0; c < D_h; ++c) q_u[c] = qr[c] * qn;
        float* op = out_gated.data() + bh * D_h;
        for (int64_t row = 0; row < D_h; ++row) op[row] = dot_f32(S + row * D_h, q_u, D_h);
        u_sum_heads += std::min(u_acc * inv_nh, 1.5f);
    }

    rms_norm_raw_f32(out_gated.data(), out_norm_w.data_ptr<float>(), out_gated.data(), tot_dim, static_cast<float>(out_norm_eps));
    mul_inplace_f32(out_gated.data(), g_out.data(), tot_dim);

    // 5. T-MAC out_proj + residual add
    auto h_out = torch::empty({1, D_mod}, h.options().dtype(torch::kFloat32));
    tmac_gemv_raw_impl(
        out_gated.data(),
        o_p.data_ptr<uint8_t>(),
        o_sc.data_ptr<float>(),
        o_hb ? o_b.data_ptr<float>() : nullptr,
        h_out.data_ptr<float>(),
        hp,
        D_mod,
        tot_dim,
        o_kb,
        true,
        o_hb
    );
    return {h_out, static_cast<double>(u_sum_heads / static_cast<float>(H))};
}

inline void linear_silu_linear_raw(
    const float* x_in,
    int64_t in_dim,
    const float* norm_w,
    float eps,
    const float* w1p,
    const float* b1p,
    int64_t out1,
    const float* w2p,
    const float* b2p,
    int64_t out2,
    int64_t act_mode,
    float* dst
) {
    thread_local std::vector<float> xn_buf;
    thread_local std::vector<float> h1_buf;
    if (norm_w != nullptr) {
        if (static_cast<int64_t>(xn_buf.size()) < in_dim) xn_buf.resize(static_cast<size_t>(in_dim));
        rms_norm_raw_f32(x_in, norm_w, xn_buf.data(), in_dim, eps);
        x_in = xn_buf.data();
    }
    if (w2p == nullptr) {
        for (int64_t j = 0; j < out1; ++j) {
            const float v = dot_f32(x_in, w1p + j * in_dim, in_dim) + (b1p ? b1p[j] : 0.0f);
            dst[j] = apply_act_mode(v, act_mode);
        }
        return;
    }
    if (static_cast<int64_t>(h1_buf.size()) < out1) h1_buf.resize(static_cast<size_t>(out1));
    for (int64_t j = 0; j < out1; ++j) {
        const float v = dot_f32(x_in, w1p + j * in_dim, in_dim) + (b1p ? b1p[j] : 0.0f);
        h1_buf[j] = silu_f32(v);
    }
    for (int64_t m = 0; m < out2; ++m) {
        const float v = dot_f32(h1_buf.data(), w2p + m * out1, out1) + (b2p ? b2p[m] : 0.0f);
        dst[m] = apply_act_mode(v, act_mode);
    }
}

void denseptr_push_sal_byte_cpu(
    int64_t tok_id,
    int64_t z_w_ptr,
    int64_t z_q_ptr,
    torch::Tensor h_byte,
    torch::Tensor sal_w_nw, double sal_w_eps,
    torch::Tensor sal_w_w1, torch::Tensor sal_w_b1,
    torch::Tensor sal_w_w2, torch::Tensor sal_w_b2,
    torch::Tensor sal_q_nw, double sal_q_eps,
    torch::Tensor sal_q_w1, torch::Tensor sal_q_b1,
    torch::Tensor sal_q_w2, torch::Tensor sal_q_b2,
    torch::Tensor ng3,
    torch::Tensor ng4,
    torch::Tensor ring_tok,
    torch::Tensor ring_zw,
    torch::Tensor ring_zq,
    int64_t hash_buckets
) {
    const int64_t D = h_byte.size(-1);
    const float* hb = h_byte.data_ptr<float>();
    float w_sw[2], w_sq[2];
    linear_silu_linear_raw(
        hb, D,
        sal_w_nw.data_ptr<float>(), static_cast<float>(sal_w_eps),
        sal_w_w1.data_ptr<float>(), sal_w_b1.numel() > 0 ? sal_w_b1.data_ptr<float>() : nullptr, sal_w_w1.size(0),
        sal_w_w2.data_ptr<float>(), sal_w_b2.numel() > 0 ? sal_w_b2.data_ptr<float>() : nullptr, sal_w_w2.size(0),
        1, w_sw
    );
    linear_silu_linear_raw(
        hb, D,
        sal_q_nw.data_ptr<float>(), static_cast<float>(sal_q_eps),
        sal_q_w1.data_ptr<float>(), sal_q_b1.numel() > 0 ? sal_q_b1.data_ptr<float>() : nullptr, sal_q_w1.size(0),
        sal_q_w2.data_ptr<float>(), sal_q_b2.numel() > 0 ? sal_q_b2.data_ptr<float>() : nullptr, sal_q_w2.size(0),
        1, w_sq
    );

    const int64_t P = ring_tok.size(1);
    const int64_t d_h = ng3.size(1);
    const int64_t lex_dim = 2 * d_h;

    int16_t* rt = ring_tok.data_ptr<int16_t>();
    const int64_t t0 = tok_id;
    const int64_t t1 = static_cast<int64_t>(rt[P - 1]);
    const int64_t t2 = static_cast<int64_t>(rt[P - 2]);
    const int64_t t3 = static_cast<int64_t>(rt[P - 3]);
    for (int64_t p = 0; p < P - 1; ++p) rt[p] = rt[p + 1];
    rt[P - 1] = static_cast<int16_t>(t0);

    const bool v3 = (t0 >= 3) && (t1 >= 3) && (t2 >= 3);
    const bool v4 = v3 && (t3 >= 3);
    const int64_t raw3 = t0 * 1009 + t1 * 263 + t2 * 67 + 17;
    const int64_t raw4 = t0 * 131071 + t1 * 4099 + t2 * 257 + t3 * 31 + 53;
    const bool pow2 = (hash_buckets & (hash_buckets - 1)) == 0;
    const int64_t h3 = pow2 ? (raw3 & (hash_buckets - 1)) : (((raw3 % hash_buckets) + hash_buckets) % hash_buckets);
    const int64_t h4 = pow2 ? (raw4 & (hash_buckets - 1)) : (((raw4 % hash_buckets) + hash_buckets) % hash_buckets);

    const float* ng3_row = ng3.data_ptr<float>() + h3 * d_h;
    const float* ng4_row = ng4.data_ptr<float>() + h4 * d_h;
    float* zw_dst = ring_zw.data_ptr<float>() + z_w_ptr * lex_dim;
    float* zq_dst = ring_zq.data_ptr<float>() + z_q_ptr * lex_dim;

    const float sw0 = v3 ? w_sw[0] : 0.0f;
    const float sw1 = v4 ? w_sw[1] : 0.0f;
    const float sq0 = v3 ? w_sq[0] : 0.0f;
    const float sq1 = v4 ? w_sq[1] : 0.0f;
    for (int64_t d = 0; d < d_h; ++d) {
        const float u3 = ng3_row[d];
        const float u4 = ng4_row[d];
        zw_dst[d] = sw0 * u3;
        zw_dst[d_h + d] = sw1 * u4;
        zq_dst[d] = sq0 * u3;
        zq_dst[d_h + d] = sq1 * u4;
    }
}

int64_t denseptr_write_chunk_v6_cpu(
    torch::Tensor h_t,
    std::vector<double> u_vals,
    int64_t chunk_idx,
    int64_t byte_idx,
    int64_t n_fill,
    int64_t cap,
    torch::Tensor sem_k_nw, double sem_k_eps,
    torch::Tensor sem_k_w, torch::Tensor sem_k_b,
    torch::Tensor ptr_tok_emb,
    torch::Tensor ptr_c1_wt, torch::Tensor ptr_c1_b,
    torch::Tensor ptr_c2_wt, torch::Tensor ptr_c2_b,
    torch::Tensor ptr_k_nw, double ptr_k_eps,
    torch::Tensor surp_b_w, torch::Tensor surp_b_b,
    torch::Tensor pay_val_w, torch::Tensor pay_val_b,
    torch::Tensor last_u_q,
    torch::Tensor ring_zw,
    torch::Tensor ring_tok,
    torch::Tensor k_lex,
    torch::Tensor k_sem,
    torch::Tensor payload_tok,
    torch::Tensor b_slot,
    torch::Tensor evict_score,
    torch::Tensor write_chunk_pos,
    torch::Tensor write_byte_pos,
    torch::Tensor valid_slot
) {
    const int64_t D_mod = h_t.size(-1);
    const int64_t W_w = ring_zw.size(1);
    const int64_t lex_dim = ring_zw.size(2);
    const int64_t d_h = lex_dim / 2;
    const int64_t sem_dim = k_sem.size(2);
    const int64_t P = payload_tok.size(2);
    const int64_t ptr_dim = ptr_tok_emb.size(1);
    const int64_t vocab_size = ptr_tok_emb.size(0);
    const int64_t n_surp = static_cast<int64_t>(u_vals.size());

    // 1. Update last_u_q & compute u_mean, u_shift
    float* luq = last_u_q.data_ptr<float>();
    alignas(64) float u_shift[32];
    float u_sum = 0.0f;
    for (int64_t i = 0; i < n_surp; ++i) {
        const float uv = static_cast<float>(u_vals[i]);
        luq[i] = uv;
        u_shift[i] = uv - 0.5f;
        u_sum += uv;
    }
    const float u_mean = u_sum / static_cast<float>(n_surp);

    // 2. Pool ring_z_w -> k_lex_t
    alignas(64) float pw3[64], pw4[64], kl3[64], kl4[64];
    std::memset(pw3, 0, static_cast<size_t>(d_h) * sizeof(float));
    std::memset(pw4, 0, static_cast<size_t>(d_h) * sizeof(float));
    const float* rzw = ring_zw.data_ptr<float>();
    for (int64_t w = 0; w < W_w; ++w) {
        const float* row = rzw + w * lex_dim;
        for (int64_t d = 0; d < d_h; ++d) {
            pw3[d] += row[d];
            pw4[d] += row[d_h + d];
        }
    }
    const float inv_ww = 1.0f / static_cast<float>(W_w);
    for (int64_t d = 0; d < d_h; ++d) {
        pw3[d] *= inv_ww;
        pw4[d] *= inv_ww;
    }
    safe_unit_denseptr(pw3, kl3, d_h);
    safe_unit_denseptr(pw4, kl4, d_h);

    // 3. k_sem_t = safe_unit(sem_k_proj(rms_norm(h_t)))
    alignas(64) float k_sem_raw[64], k_sem_u[64];
    linear_silu_linear_raw(
        h_t.data_ptr<float>(), D_mod,
        sem_k_nw.data_ptr<float>(), static_cast<float>(sem_k_eps),
        sem_k_w.data_ptr<float>(), sem_k_b.numel() > 0 ? sem_k_b.data_ptr<float>() : nullptr, sem_dim,
        nullptr, nullptr, 0, 0, k_sem_raw
    );
    safe_unit_denseptr(k_sem_raw, k_sem_u, sem_dim);

    // 4. Encode payload keys from chronological ring_tok -> ptr_k_mean
    const int16_t* rt = ring_tok.data_ptr<int16_t>();
    const float* p_emb_w = ptr_tok_emb.data_ptr<float>();
    const float* c1_wt = ptr_c1_wt.data_ptr<float>();
    const float* c1_b = ptr_c1_b.data_ptr<float>();
    const float* c2_wt = ptr_c2_wt.data_ptr<float>();
    const float* c2_b = ptr_c2_b.data_ptr<float>();
    const float* pn_w = ptr_k_nw.data_ptr<float>();
    const float pn_eps = static_cast<float>(ptr_k_eps);
    const int64_t k5_dim = 5 * ptr_dim;
    const int64_t k3_dim = 3 * ptr_dim;

    alignas(64) float emb_pad[(32 + 4) * 32];
    alignas(64) float x1_pad[(32 + 2) * 32];
    alignas(64) float x2_p[32];
    alignas(64) float pk_mean[32];
    std::memset(emb_pad, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(emb_pad + (P + 2) * ptr_dim, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(x1_pad, 0, static_cast<size_t>(ptr_dim) * sizeof(float));
    std::memset(x1_pad + (P + 1) * ptr_dim, 0, static_cast<size_t>(ptr_dim) * sizeof(float));
    std::memset(pk_mean, 0, static_cast<size_t>(ptr_dim) * sizeof(float));

    for (int64_t p = 0; p < P; ++p) {
        int32_t tid = static_cast<int32_t>(rt[p]);
        if (tid < 0) tid = 0;
        if (tid >= vocab_size) tid = static_cast<int32_t>(vocab_size - 1);
        std::memcpy(
            emb_pad + (p + 2) * ptr_dim,
            p_emb_w + static_cast<int64_t>(tid) * ptr_dim,
            static_cast<size_t>(ptr_dim) * sizeof(float)
        );
    }
    for (int64_t p = 0; p < P; ++p) {
        const float* src5 = emb_pad + p * ptr_dim;
        float* dst1 = x1_pad + (p + 1) * ptr_dim;
        for (int64_t co = 0; co < ptr_dim; ++co) {
            dst1[co] = silu_f32(c1_b[co] + dot_f32(src5, c1_wt + co * k5_dim, k5_dim));
        }
    }
    for (int64_t p = 0; p < P; ++p) {
        const float* src3 = x1_pad + p * ptr_dim;
        const float* res1 = x1_pad + (p + 1) * ptr_dim;
        for (int64_t co = 0; co < ptr_dim; ++co) {
            x2_p[co] = res1[co] + silu_f32(c2_b[co] + dot_f32(src3, c2_wt + co * k3_dim, k3_dim));
        }
        rms_norm_raw_f32(x2_p, pn_w, x2_p, ptr_dim, pn_eps);
        const float inv_kn = 1.0f / std::max(std::sqrt(dot_f32(x2_p, x2_p, ptr_dim)), 1e-6f);
        for (int64_t c = 0; c < ptr_dim; ++c) pk_mean[c] += x2_p[c] * inv_kn;
    }
    const float inv_P = 1.0f / static_cast<float>(P);
    for (int64_t c = 0; c < ptr_dim; ++c) pk_mean[c] *= inv_P;

    // 5. V6 b_slot & evict_score
    const float sb_u = dot_f32(surp_b_w.data_ptr<float>(), u_shift, n_surp)
        + (surp_b_b.numel() > 0 ? surp_b_b.data_ptr<float>()[0] : 0.0f);
    const float sb_p = dot_f32(pay_val_w.data_ptr<float>(), pk_mean, ptr_dim)
        + (pay_val_b.numel() > 0 ? pay_val_b.data_ptr<float>()[0] : 0.0f);
    const float b_val = 1.2f * std::tanh(sb_u + sb_p);
    const float ev_val = u_mean + 0.5f * sigmoid_f32(b_val);

    // 6. Surprise-gated slot selection with exact oldest-chunk tie-break
    int64_t idx = 0;
    int64_t new_n_fill = n_fill;
    float* evp = evict_score.data_ptr<float>();
    int32_t* wcp = write_chunk_pos.data_ptr<int32_t>();
    if (n_fill < cap) {
        idx = n_fill;
        new_n_fill = n_fill + 1;
    } else {
        float min_u = evp[0];
        for (int64_t i = 1; i < cap; ++i) {
            if (evp[i] < min_u) min_u = evp[i];
        }
        const float thresh = min_u + 1e-12f;
        int64_t best_i = 0;
        int64_t best_key = chunk_idx + 2;
        for (int64_t i = 0; i < cap; ++i) {
            const int64_t key = (evp[i] <= thresh) ? static_cast<int64_t>(wcp[i]) : (chunk_idx + 2);
            if (i == 0 || key < best_key) {
                best_key = key;
                best_i = i;
            }
        }
        idx = best_i;
    }

    float* kl_dst = k_lex.data_ptr<float>() + idx * lex_dim;
    std::memcpy(kl_dst, kl3, static_cast<size_t>(d_h) * sizeof(float));
    std::memcpy(kl_dst + d_h, kl4, static_cast<size_t>(d_h) * sizeof(float));
    std::memcpy(k_sem.data_ptr<float>() + idx * sem_dim, k_sem_u, static_cast<size_t>(sem_dim) * sizeof(float));
    std::memcpy(payload_tok.data_ptr<int16_t>() + idx * P, rt, static_cast<size_t>(P) * sizeof(int16_t));
    b_slot.data_ptr<float>()[idx] = b_val;
    evp[idx] = ev_val;
    wcp[idx] = static_cast<int32_t>(chunk_idx);
    write_byte_pos.data_ptr<int32_t>()[idx] = static_cast<int32_t>(byte_idx);
    valid_slot.data_ptr<bool>()[idx] = true;
    return new_n_fill;
}

std::tuple<torch::Tensor, torch::Tensor, double, double, torch::Tensor, bool> denseptr_read_v6_full_cpu(
    torch::Tensor dec_pre,
    torch::Tensor last_u_q,
    torch::Tensor ring_zq,
    torch::Tensor k_lex,
    torch::Tensor k_sem,
    torch::Tensor payload_tok,
    torch::Tensor b_slot,
    torch::Tensor write_chunk_pos,
    torch::Tensor write_byte_pos,
    torch::Tensor valid_slot,
    torch::Tensor ring_tok,
    torch::Tensor sem_q_nw, double sem_q_eps, torch::Tensor sem_q_w,
    torch::Tensor ptr_q_nw, double ptr_q_eps, torch::Tensor ptr_q_w,
    torch::Tensor null_q_w, torch::Tensor null_u_w,
    torch::Tensor ptr_tok_emb,
    torch::Tensor ptr_c1_wt, torch::Tensor ptr_c1_b,
    torch::Tensor ptr_c2_wt, torch::Tensor ptr_c2_b,
    torch::Tensor ptr_k_nw, double ptr_k_eps,
    torch::Tensor tok_emb_w,
    torch::Tensor lex_scale_logit,
    torch::Tensor sem_scale_logit,
    torch::Tensor ptr_scale_logit,
    torch::Tensor cont_match_logit,
    torch::Tensor null_bias,
    torch::Tensor null_len_logit,
    torch::Tensor recency_logit,
    torch::Tensor cg_w1, torch::Tensor cg_b1, torch::Tensor cg_w2, torch::Tensor cg_b2,
    torch::Tensor ce_w1, torch::Tensor ce_b1, torch::Tensor ce_w2, torch::Tensor ce_b2,
    torch::Tensor mr_nw, double mr_eps,
    torch::Tensor mr_w1, torch::Tensor mr_b1, torch::Tensor mr_w2, torch::Tensor mr_b2,
    torch::Tensor miss_nw, double miss_eps,
    torch::Tensor mg_w1, torch::Tensor mg_b1, torch::Tensor mg_w2, torch::Tensor mg_b2,
    torch::Tensor mf_w1, torch::Tensor mf_b1, torch::Tensor mf_w2, torch::Tensor mf_b2,
    int64_t n_cur,
    int64_t cur_chunk_idx,
    int64_t cur_byte_idx,
    int64_t top_k,
    int64_t min_byte_lag
) {
    const int64_t D = dec_pre.size(-1);
    const int64_t V = tok_emb_w.size(0);
    const int64_t n_surp = last_u_q.size(-1);
    auto copy_probs = torch::zeros({1, V}, dec_pre.options());
    auto empty_miss = torch::empty({0}, dec_pre.options());

    if (n_cur <= 0) {
        return {dec_pre, copy_probs, 0.0, 0.0, empty_miss, false};
    }

    const int64_t W_q = ring_zq.size(1);
    const int64_t lex_dim = ring_zq.size(2);
    const int64_t d_h = lex_dim / 2;
    const int64_t sem_dim = k_sem.size(2);
    const int64_t P = payload_tok.size(2);
    const int64_t ptr_dim = ptr_q_w.size(0);
    const int64_t K_cur = std::min(top_k, n_cur);

    const float* dp_ptr = dec_pre.data_ptr<float>();
    thread_local std::vector<float> q_null_n;
    if (static_cast<int64_t>(q_null_n.size()) < D) q_null_n.resize(static_cast<size_t>(D));

    alignas(64) float q_sem_raw[64], q_sem[64], q_ptr_raw[32], q_ptr[32];
    linear_silu_linear_raw(
        dp_ptr, D,
        sem_q_nw.data_ptr<float>(), static_cast<float>(sem_q_eps),
        sem_q_w.data_ptr<float>(), nullptr, sem_dim,
        nullptr, nullptr, 0, 0, q_sem_raw
    );
    rms_norm_raw_f32(dp_ptr, ptr_q_nw.data_ptr<float>(), q_null_n.data(), D, static_cast<float>(ptr_q_eps));
    linear_silu_linear_raw(
        q_null_n.data(), D, nullptr, 0.0f,
        ptr_q_w.data_ptr<float>(), nullptr, ptr_dim,
        nullptr, nullptr, 0, 0, q_ptr_raw
    );
    const float nq_v = dot_f32(q_null_n.data(), null_q_w.data_ptr<float>(), D);
    alignas(64) float u_shift[32];
    const float* luq = last_u_q.data_ptr<float>();
    for (int64_t i = 0; i < n_surp; ++i) u_shift[i] = luq[i] - 0.5f;
    const float nu_v = dot_f32(u_shift, null_u_w.data_ptr<float>(), n_surp);
    const float qsm = 2.5f * std::tanh(nq_v + nu_v);

    // 1. Query lexical & semantic unit vectors
    alignas(64) float pq3[64], pq4[64], ql3[64], ql4[64];
    std::memset(pq3, 0, static_cast<size_t>(d_h) * sizeof(float));
    std::memset(pq4, 0, static_cast<size_t>(d_h) * sizeof(float));
    const float* rzq_p = ring_zq.data_ptr<float>();
    for (int64_t w = 0; w < W_q; ++w) {
        const float* row = rzq_p + w * lex_dim;
        for (int64_t d = 0; d < d_h; ++d) {
            pq3[d] += row[d];
            pq4[d] += row[d_h + d];
        }
    }
    const float inv_wq = 1.0f / static_cast<float>(W_q);
    for (int64_t d = 0; d < d_h; ++d) {
        pq3[d] *= inv_wq;
        pq4[d] *= inv_wq;
    }
    safe_unit_denseptr(pq3, ql3, d_h);
    safe_unit_denseptr(pq4, ql4, d_h);
    safe_unit_denseptr(q_sem_raw, q_sem, sem_dim);
    safe_unit_denseptr(q_ptr_raw, q_ptr, ptr_dim);

    // 2. V6 scalar params
    const float* lsl = lex_scale_logit.data_ptr<float>();
    const float s_lex3 = clamp_f32(softplus_f32(lsl[0]), 2.0f, 24.0f);
    const float s_lex4 = clamp_f32(softplus_f32(lsl[1]), 2.0f, 24.0f);
    const float ptr_scale = clamp_f32(softplus_f32(ptr_scale_logit.data_ptr<float>()[0]), 2.0f, 24.0f);
    const float cont_scale = clamp_f32(softplus_f32(cont_match_logit.data_ptr<float>()[0]), 0.0f, 10.0f);
    const float null_base = clamp_f32(null_bias.data_ptr<float>()[0], -4.0f, 14.0f);
    const float s_sem = clamp_f32(softplus_f32(sem_scale_logit.data_ptr<float>()[0]), 0.0f, 6.0f);
    const float null_len_c = clamp_f32(softplus_f32(null_len_logit.data_ptr<float>()[0]), 0.20f, 0.90f);
    const float gamma_rec = 4.0f * clamp_f32(softplus_f32(recency_logit.data_ptr<float>()[0]), 0.0f, 7.0f);

    const int64_t byte_thresh = cur_byte_idx - min_byte_lag;
    const float c_denom = static_cast<float>(cur_chunk_idx > 1 ? cur_chunk_idx : 1);

    thread_local std::vector<float> sim_m_buf, sr_m_buf;
    thread_local std::vector<uint8_t> vis_buf;
    if (static_cast<int64_t>(sim_m_buf.size()) < n_cur) {
        sim_m_buf.resize(static_cast<size_t>(n_cur));
        sr_m_buf.resize(static_cast<size_t>(n_cur));
        vis_buf.resize(static_cast<size_t>(n_cur));
    }
    const float* kl_p = k_lex.data_ptr<float>();
    const float* ks_p = k_sem.data_ptr<float>();
    const float* bs_p = b_slot.data_ptr<float>();
    const int32_t* wc_p = write_chunk_pos.data_ptr<int32_t>();
    const int32_t* wb_p = write_byte_pos.data_ptr<int32_t>();
    const bool* vs_p = valid_slot.data_ptr<bool>();

    int64_t n_vis = 0;
    float s_max_acc = -1e30f;
    float lex_max_acc = -1e30f;
    for (int64_t n = 0; n < n_cur; ++n) {
        const bool vis_n = vs_p[n] && (static_cast<int64_t>(wb_p[n]) <= byte_thresh);
        vis_buf[n] = vis_n ? 1 : 0;
        if (!vis_n) {
            sim_m_buf[n] = -1e4f;
            sr_m_buf[n] = -1e4f;
            continue;
        }
        const float* kl_n = kl_p + n * lex_dim;
        const float cos3 = dot_f32(ql3, kl_n, d_h);
        const float cos4 = dot_f32(ql4, kl_n + d_h, d_h);
        const float cos_sem = dot_f32(q_sem, ks_p + n * sem_dim, sem_dim);
        const float cos_sem_eff = softplus_f32(6.0f * (cos_sem - 0.20f)) / 6.0f;
        const float bs = bs_p[n];
        const float sim = s_lex3 * cos3 + s_lex4 * cos4 + s_sem * cos_sem_eff + bs;
        const float cos_lex_avg = 0.5f * (cos3 + cos4);
        const float mg = sigmoid_f32(16.0f * (cos_lex_avg - 0.24f)) * sigmoid_f32(1.5f * (bs + 1.0f));
        const float rel_pos = clamp_f32(static_cast<float>(wc_p[n]) / c_denom, 0.0f, 1.0f);
        const float sr = sim + gamma_rec * mg * rel_pos;
        sim_m_buf[n] = sim;
        sr_m_buf[n] = sr;
        n_vis += 1;
        if (sim > s_max_acc) s_max_acc = sim;
        if (cos_lex_avg > lex_max_acc) lex_max_acc = cos_lex_avg;
    }

    if (n_vis <= 0) {
        return {dec_pre, copy_probs, 0.0, 0.0, empty_miss, false};
    }

    const float s_null = null_base + qsm + null_len_c * std::sqrt(std::log1p(static_cast<float>(n_vis)));
    const float s_max = s_max_acc;
    const float m_hit = std::max(s_null, s_max);
    const float exp_null = std::exp(clamp_f32(s_null - m_hit, -60.0f, 20.0f));
    float sum_sim = 0.0f;
    for (int64_t n = 0; n < n_cur; ++n) {
        if (vis_buf[n]) sum_sim += std::exp(clamp_f32(sim_m_buf[n] - m_hit, -60.0f, 20.0f));
    }
    const float c_hit = clamp_f32(sum_sim / std::max(exp_null + sum_sim, 1e-6f), 0.0f, 1.0f);

    // 3. Deterministic smallest-index top-K
    int64_t top_idx[8];
    float top_val[8];
    uint8_t top_vis[8];
    for (int64_t k = 0; k < K_cur; ++k) {
        int64_t best_i = 0;
        float best_v = -1e30f;
        for (int64_t n = 0; n < n_cur; ++n) {
            bool used = false;
            for (int64_t prev = 0; prev < k; ++prev) {
                if (top_idx[prev] == n) { used = true; break; }
            }
            if (!used && sr_m_buf[n] > best_v) {
                best_v = sr_m_buf[n];
                best_i = n;
            }
        }
        top_idx[k] = best_i;
        top_val[k] = best_v;
        top_vis[k] = vis_buf[best_i];
    }
    float tv_max = -1e30f;
    for (int64_t k = 0; k < K_cur; ++k) {
        const float vk = top_vis[k] ? top_val[k] : -1e4f;
        if (vk > tv_max) tv_max = vk;
    }
    float p_slot[8];
    float exp_slot_sum = 0.0f;
    for (int64_t k = 0; k < K_cur; ++k) {
        if (top_vis[k]) {
            p_slot[k] = std::exp(clamp_f32(top_val[k] - tv_max, -60.0f, 20.0f));
            exp_slot_sum += p_slot[k];
        } else {
            p_slot[k] = 0.0f;
        }
    }
    const float inv_slot_sum = 1.0f / std::max(exp_slot_sum, 1e-6f);
    for (int64_t k = 0; k < K_cur; ++k) p_slot[k] *= inv_slot_sum;

    // 4. Coalesced padded payload conv1+conv2 -> ptr_logits -> copy_probs + mem_emb
    const int16_t* pay_all = payload_tok.data_ptr<int16_t>();
    const int16_t* rt = ring_tok.data_ptr<int16_t>();
    const int32_t prev1 = static_cast<int32_t>(rt[P - 1]);
    const int32_t prev2 = static_cast<int32_t>(rt[P - 2]);
    const int32_t prev3 = static_cast<int32_t>(rt[P - 3]);
    const int32_t p1_raw = prev1 - 3;
    const bool p1_ws = (prev1 >= 3) && (p1_raw == 0x20 || (p1_raw >= 0x09 && p1_raw <= 0x0D));

    const float* p_emb_w = ptr_tok_emb.data_ptr<float>();
    const float* c1_wt = ptr_c1_wt.data_ptr<float>();
    const float* c1_b = ptr_c1_b.data_ptr<float>();
    const float* c2_wt = ptr_c2_wt.data_ptr<float>();
    const float* c2_b = ptr_c2_b.data_ptr<float>();
    const float* pn_w = ptr_k_nw.data_ptr<float>();
    const float pn_eps = static_cast<float>(ptr_k_eps);
    const float* te_w = tok_emb_w.data_ptr<float>();

    thread_local std::vector<float> mem_emb_buf;
    if (static_cast<int64_t>(mem_emb_buf.size()) < D) mem_emb_buf.resize(static_cast<size_t>(D));
    std::memset(mem_emb_buf.data(), 0, static_cast<size_t>(D) * sizeof(float));

    float* cp_out = copy_probs.data_ptr<float>();
    float cont_mass = 0.0f;
    alignas(64) float emb_pad[(32 + 4) * 32];
    alignas(64) float x1_pad[(32 + 2) * 32];
    alignas(64) float x2_p[32];
    float ptr_lg[32];
    int32_t tok_k[32];
    uint8_t eq12_k[32];
    const int64_t k5_dim = 5 * ptr_dim;
    const int64_t k3_dim = 3 * ptr_dim;
    std::memset(emb_pad, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(emb_pad + (P + 2) * ptr_dim, 0, static_cast<size_t>(2 * ptr_dim) * sizeof(float));
    std::memset(x1_pad, 0, static_cast<size_t>(ptr_dim) * sizeof(float));
    std::memset(x1_pad + (P + 1) * ptr_dim, 0, static_cast<size_t>(ptr_dim) * sizeof(float));

    for (int64_t k = 0; k < K_cur; ++k) {
        if (p_slot[k] <= 0.0f) continue;
        const int16_t* pay_k = pay_all + top_idx[k] * P;
        for (int64_t p = 0; p < P; ++p) {
            int32_t tid = static_cast<int32_t>(pay_k[p]);
            if (tid < 0) tid = 0;
            if (tid >= V) tid = static_cast<int32_t>(V - 1);
            tok_k[p] = tid;
            std::memcpy(emb_pad + (p + 2) * ptr_dim, p_emb_w + static_cast<int64_t>(tid) * ptr_dim, static_cast<size_t>(ptr_dim) * sizeof(float));
        }
        for (int64_t p = 0; p < P; ++p) {
            const float* src5 = emb_pad + p * ptr_dim;
            float* dst1 = x1_pad + (p + 1) * ptr_dim;
            for (int64_t co = 0; co < ptr_dim; ++co) {
                dst1[co] = silu_f32(c1_b[co] + dot_f32(src5, c1_wt + co * k5_dim, k5_dim));
            }
        }
        bool any_valid = false;
        float ptr_max = -1e30f;
        for (int64_t p = 0; p < P; ++p) {
            const float* src3 = x1_pad + p * ptr_dim;
            const float* res1 = x1_pad + (p + 1) * ptr_dim;
            for (int64_t co = 0; co < ptr_dim; ++co) {
                x2_p[co] = res1[co] + silu_f32(c2_b[co] + dot_f32(src3, c2_wt + co * k3_dim, k3_dim));
            }
            rms_norm_raw_f32(x2_p, pn_w, x2_p, ptr_dim, pn_eps);
            const float inv_kn = 1.0f / std::max(std::sqrt(dot_f32(x2_p, x2_p, ptr_dim)), 1e-6f);
            float lg = dot_f32(q_ptr, x2_p, ptr_dim) * inv_kn * ptr_scale;

            const int32_t tm1 = (p >= 1) ? tok_k[p - 1] : 0;
            const int32_t tm2 = (p >= 2) ? tok_k[p - 2] : 0;
            const int32_t tm3 = (p >= 3) ? tok_k[p - 3] : 0;
            const bool eq1_any = (tm1 == prev1) && (prev1 >= 3);
            const bool eq1 = eq1_any && !p1_ws;
            const bool eq2 = eq1_any && (tm2 == prev2) && (prev2 >= 3);
            const bool eq3 = eq2 && (tm3 == prev3) && (prev3 >= 3);
            lg += cont_scale * ((eq1 ? 1.0f : 0.0f) + (eq2 ? 1.5f : 0.0f) + (eq3 ? 2.0f : 0.0f));
            eq12_k[p] = (eq1 || eq2) ? 1 : 0;

            if (tok_k[p] > 0) {
                ptr_lg[p] = lg;
                any_valid = true;
                if (lg > ptr_max) ptr_max = lg;
            } else {
                ptr_lg[p] = -1e4f;
            }
        }
        if (!any_valid) ptr_max = 0.0f;
        float exp_ptr[32];
        float exp_sum = 0.0f;
        for (int64_t p = 0; p < P; ++p) {
            if (tok_k[p] > 0) {
                exp_ptr[p] = std::exp(clamp_f32(ptr_lg[p] - ptr_max, -60.0f, 20.0f));
                exp_sum += exp_ptr[p];
            } else {
                exp_ptr[p] = 0.0f;
            }
        }
        const float scale_kp = p_slot[k] / std::max(exp_sum, 1e-6f);
        for (int64_t p = 0; p < P; ++p) {
            const float w_kp = exp_ptr[p] * scale_kp;
            if (w_kp > 0.0f) {
                const int32_t tid = tok_k[p];
                cp_out[tid] += w_kp;
                if (eq12_k[p]) cont_mass += w_kp;
                axpy_f32(mem_emb_buf.data(), te_w + static_cast<int64_t>(tid) * D, w_kp, D);
            }
        }
    }

    float ptr_top1 = 0.0f;
    for (int64_t v = 0; v < V; ++v) {
        if (cp_out[v] > ptr_top1) ptr_top1 = cp_out[v];
    }
    float ev5[5];
    ev5[0] = c_hit;
    ev5[1] = clamp_f32((s_max - s_null) / 8.0f, -2.0f, 2.0f);
    ev5[2] = ptr_top1;
    ev5[3] = clamp_f32(lex_max_acc, -1.0f, 1.0f);
    ev5[4] = cont_mass;

    // 5. V6 copy_gate + copy_ev -> g_copy
    thread_local std::vector<float> gate_in;
    const int64_t gate_dim = D + n_surp + 4;
    if (static_cast<int64_t>(gate_in.size()) < gate_dim) gate_in.resize(static_cast<size_t>(gate_dim));
    std::memcpy(gate_in.data(), dp_ptr, static_cast<size_t>(D) * sizeof(float));
    std::memcpy(gate_in.data() + D, u_shift, static_cast<size_t>(n_surp) * sizeof(float));
    std::memcpy(gate_in.data() + D + n_surp, ev5, 4 * sizeof(float));

    float g_logit = 0.0f, ev_logit = 0.0f;
    linear_silu_linear_raw(
        gate_in.data(), gate_dim, nullptr, 0.0f,
        cg_w1.data_ptr<float>(), cg_b1.numel() > 0 ? cg_b1.data_ptr<float>() : nullptr, cg_w1.size(0),
        cg_w2.data_ptr<float>(), cg_b2.numel() > 0 ? cg_b2.data_ptr<float>() : nullptr, 1,
        0, &g_logit
    );
    linear_silu_linear_raw(
        ev5, 5, nullptr, 0.0f,
        ce_w1.data_ptr<float>(), ce_b1.numel() > 0 ? ce_b1.data_ptr<float>() : nullptr, ce_w1.size(0),
        ce_w2.data_ptr<float>(), ce_b2.numel() > 0 ? ce_b2.data_ptr<float>() : nullptr, 1,
        0, &ev_logit
    );
    const float g_copy = sigmoid_f32(g_logit + ev_logit);

    // 6. V6 mem_read residual -> dec_post_in
    auto dec_post_in = torch::empty({1, D}, dec_pre.options());
    float* dpi_p = dec_post_in.data_ptr<float>();
    thread_local std::vector<float> mr_out;
    if (static_cast<int64_t>(mr_out.size()) < D) mr_out.resize(static_cast<size_t>(D));
    linear_silu_linear_raw(
        mem_emb_buf.data(), D,
        mr_nw.data_ptr<float>(), static_cast<float>(mr_eps),
        mr_w1.data_ptr<float>(), mr_b1.numel() > 0 ? mr_b1.data_ptr<float>() : nullptr, mr_w1.size(0),
        mr_w2.data_ptr<float>(), mr_b2.numel() > 0 ? mr_b2.data_ptr<float>() : nullptr, D,
        0, mr_out.data()
    );
    std::memcpy(dpi_p, dp_ptr, static_cast<size_t>(D) * sizeof(float));
    axpy_f32(dpi_p, mr_out.data(), c_hit, D);

    // 7. V6 miss_gate + miss_logits
    thread_local std::vector<float> dec_m_n;
    if (static_cast<int64_t>(dec_m_n.size()) < D) dec_m_n.resize(static_cast<size_t>(D));
    rms_norm_raw_f32(dp_ptr, miss_nw.data_ptr<float>(), dec_m_n.data(), D, static_cast<float>(miss_eps));
    float g_miss = 0.0f;
    if (g_copy > 0.0f) {
        linear_silu_linear_raw(
            dec_m_n.data(), D, nullptr, 0.0f,
            mg_w1.data_ptr<float>(), mg_b1.numel() > 0 ? mg_b1.data_ptr<float>() : nullptr, mg_w1.size(0),
            mg_w2.data_ptr<float>(), mg_b2.numel() > 0 ? mg_b2.data_ptr<float>() : nullptr, 1,
            1, &g_miss
        );
    }
    const float miss_gate = 1.0f - (1.0f - g_copy) * (1.0f - g_miss);
    const float omc = 1.0f - c_hit;
    const float miss_w = clamp_f32(miss_gate * omc * omc, 0.0f, 1.0f);

    auto miss_logits = torch::empty({1, V}, dec_pre.options());
    float* ml_p = miss_logits.data_ptr<float>();
    linear_silu_linear_raw(
        dec_m_n.data(), D, nullptr, 0.0f,
        mf_w1.data_ptr<float>(), mf_b1.numel() > 0 ? mf_b1.data_ptr<float>() : nullptr, mf_w1.size(0),
        mf_w2.data_ptr<float>(), mf_b2.numel() > 0 ? mf_b2.data_ptr<float>() : nullptr, V,
        0, ml_p
    );
    for (int64_t v = 0; v < V; ++v) {
        ml_p[v] = miss_w * (10.0f * std::tanh(ml_p[v] * 0.1f));
    }

    return {dec_post_in, copy_probs, static_cast<double>(c_hit), static_cast<double>(g_copy), miss_logits, true};
}

std::tuple<torch::Tensor, int64_t> lm_head_fuse_cpu(
    torch::Tensor h_dec,
    torch::Tensor norm_f_w,
    double norm_f_eps,
    torch::Tensor lm_w,
    torch::Tensor lm_b,
    torch::Tensor copy_probs,
    double c_hit_val,
    double g_copy_val,
    torch::Tensor miss_logits,
    bool has_miss
) {
    const int64_t D = h_dec.size(-1);
    const int64_t V = lm_w.size(0);
    thread_local std::vector<float> hn;
    if (static_cast<int64_t>(hn.size()) < D) hn.resize(static_cast<size_t>(D));
    rms_norm_raw_f32(h_dec.data_ptr<float>(), norm_f_w.data_ptr<float>(), hn.data(), D, static_cast<float>(norm_f_eps));

    auto out = torch::empty({1, V}, h_dec.options());
    float* dst = out.data_ptr<float>();
    const float* lwp = lm_w.data_ptr<float>();
    const float* lbp = lm_b.numel() > 0 ? lm_b.data_ptr<float>() : nullptr;
    const float* cp = copy_probs.data_ptr<float>();
    const float* ml = has_miss ? miss_logits.data_ptr<float>() : nullptr;

    float mx = -1e30f;
    for (int64_t v = 0; v < V; ++v) {
        const float lv = dot_f32(hn.data(), lwp + v * D, D)
            + (lbp ? lbp[v] : 0.0f)
            + (has_miss ? ml[v] : 0.0f);
        dst[v] = lv;
        if (lv > mx) mx = lv;
    }
    float sum_e = 0.0f;
    for (int64_t v = 0; v < V; ++v) sum_e += std::exp(dst[v] - mx);
    const float lse = mx + std::log(sum_e);

    const float lam = clamp_f32(static_cast<float>(c_hit_val * g_copy_val), 0.0f, 0.995f);
    const float log1m = std::log1p(-lam);

    int64_t best_v = 0;
    float best_val = -1e30f;
    for (int64_t v = 0; v < V; ++v) {
        const float base_log = (dst[v] - lse) + log1m;
        const float cpv = clamp_f32(cp[v], 0.0f, 1.0f);
        float ov = base_log;
        if (cpv > 0.0f && lam > 0.0f) {
            const float log_cp = std::log(std::max(lam * cpv, 1e-30f));
            const float hi = base_log > log_cp ? base_log : log_cp;
            const float lo = base_log > log_cp ? log_cp : base_log;
            ov = hi + std::log1p(std::exp(lo - hi));
        }
        dst[v] = ov;
        if (ov > best_val) {
            best_val = ov;
            best_v = v;
        }
    }
    return {out, best_v};
}
"""


@lru_cache(maxsize=1)
def _load_cpu_ops_ext():
    global _CPU_BUILD_ERROR, _CPU_ISA_NAME
    if sys.platform == "win32":
        _ensure_windows_msvc_env()
    cxx = (
        shutil.which("cl")
        if sys.platform == "win32"
        else (shutil.which("g++") or shutil.which("clang++"))
    )
    if cxx is None:
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
    if cxx is None:
        _CPU_BUILD_ERROR = "No C++ compiler (g++/clang++/cl) in PATH"
        return None
    if not _has_python_headers():
        _CPU_BUILD_ERROR = "Python.h dev headers missing"
        return None

    from torch.utils.cpp_extension import load_inline

    is_msvc = Path(cxx).stem.lower() == "cl"
    if is_msvc:
        flag_attempts = [
            ("v7_avx512", ["/O2", "/EHsc", "/arch:AVX512", "/fp:fast"], []),
            ("v7_avx2", ["/O2", "/EHsc", "/arch:AVX2", "/fp:fast"], []),
            ("v7_scalar", ["/O2", "/EHsc"], []),
        ]
    else:
        flag_attempts = [
            ("v7_native", ["-O3", "-march=native", "-ffast-math"], []),
            ("v7_generic", ["-O3"], []),
        ]

    last_exc: Exception | None = None
    for tag, cflags, ldflags in flag_attempts:
        try:
            build_dir = Path(tempfile.gettempdir()) / f"calcite7_cpu_ops_v6_{tag}"
            build_dir.mkdir(parents=True, exist_ok=True)
            mod = load_inline(
                name=f"calcite7_fast_cpu_ops_v6_ext_{tag}",
                cpp_sources=[_CPP_SOURCE],
                functions=[
                    "cpu_ops_isa_name",
                    "dp_scan_cpu",
                    "ssm_step_cpu",
                    "denseptr_push_byte_cpu",
                    "denseptr_read_step_cpu",
                    "denseptr_fuse_logits_cpu",
                    "rms_norm_cpu",
                    "attnres_mix_cpu",
                    "linear_silu_linear_cpu",
                    "enc_win8_step_cpu",
                    "dec_fuse_prep_cpu",
                    "dp_prep_cpu",
                    "dp_step_fused_cpu",
                    "tmac_gemv_fast_cpu",
                    "tmac_swiglu_res_cpu",
                    "attnres_push_mix_cpu",
                    "dp_layer_tmac_step_cpu",
                    "denseptr_push_sal_byte_cpu",
                    "denseptr_write_chunk_v6_cpu",
                    "denseptr_read_v6_full_cpu",
                    "lm_head_fuse_cpu",
                ],
                extra_cflags=cflags,
                extra_ldflags=ldflags,
                build_directory=str(build_dir),
                verbose=False,
            )
            _CPU_BUILD_ERROR = None
            _CPU_ISA_NAME = str(mod.cpu_ops_isa_name())
            return mod
        except Exception as exc:
            last_exc = exc
            continue
    _CPU_BUILD_ERROR = (
        f"{type(last_exc).__name__}: {last_exc}" if last_exc else "Unknown CPU build error"
    )
    return None


def is_fast_cpu_ops_available() -> bool:
    return _load_cpu_ops_ext() is not None


def get_fast_cpu_ops_info() -> dict[str, object]:
    mod = _load_cpu_ops_ext()
    return {
        "available": mod is not None,
        "isa": _CPU_ISA_NAME,
        "build_error": _CPU_BUILD_ERROR,
    }


@torch.no_grad()
def dp_step_cpu(
    S_mat: torch.Tensor,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    b_t: torch.Tensor,
    a_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    res = mod.dp_scan_cpu(
        S_mat,
        q_t.float().unsqueeze(0).contiguous(),
        k_t.float().unsqueeze(0).contiguous(),
        v_t.float().unsqueeze(0).contiguous(),
        b_t.float().unsqueeze(0).contiguous(),
        a_t.float().unsqueeze(0).contiguous(),
        False,
    )
    return res[0].squeeze(0), res[1].squeeze(0)


@torch.no_grad()
def dp_prefill_scan_cpu(
    S_mat: torch.Tensor,
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    b_m: torch.Tensor,
    a_m: torch.Tensor,
    *,
    need_s_hist: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    res = mod.dp_scan_cpu(
        S_mat,
        q_m.float().contiguous(),
        k_m.float().contiguous(),
        v_m.float().contiguous(),
        b_m.float().contiguous(),
        a_m.float().contiguous(),
        bool(need_s_hist),
    )
    return res[0], res[1], (res[2] if need_s_hist else None)


@torch.no_grad()
def ssm_step_cpu(
    u_t: torch.Tensor,
    g_t: torch.Tensor,
    a_t: torch.Tensor,
    s_state: torch.Tensor,
    ring_u: torch.Tensor,
    conv_w: torch.Tensor,
    conv_b: torch.Tensor | None,
    ssm_norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    cb = (
        conv_b.float().contiguous()
        if conv_b is not None
        else torch.empty((0,), dtype=torch.float32)
    )
    return mod.ssm_step_cpu(
        u_t.float().contiguous(),
        g_t.float().contiguous(),
        a_t.float().contiguous(),
        s_state,
        ring_u,
        conv_w.float().contiguous(),
        cb,
        ssm_norm_w.float().contiguous(),
        float(eps),
    )


@torch.no_grad()
def denseptr_push_byte_cpu(
    tok_id: int,
    z_w_ptr: int,
    z_q_ptr: int,
    ng3: torch.Tensor,
    ng4: torch.Tensor,
    w_sw: torch.Tensor,
    w_sq: torch.Tensor,
    ring_tok: torch.Tensor,
    ring_z_w: torch.Tensor,
    ring_z_q: torch.Tensor,
    hash_buckets: int,
) -> None:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    mod.denseptr_push_byte_cpu(
        int(tok_id),
        int(z_w_ptr),
        int(z_q_ptr),
        ng3,
        ng4,
        w_sw.float().contiguous(),
        w_sq.float().contiguous(),
        ring_tok,
        ring_z_w,
        ring_z_q,
        int(hash_buckets),
    )


@torch.no_grad()
def denseptr_read_step_cpu(
    ring_z_q: torch.Tensor,
    q_sem_raw: torch.Tensor,
    q_ptr_raw: torch.Tensor,
    q_sink_mod: torch.Tensor,
    k_lex: torch.Tensor,
    k_sem: torch.Tensor,
    payload_tok: torch.Tensor,
    b_slot: torch.Tensor,
    write_chunk_pos: torch.Tensor,
    write_byte_pos: torch.Tensor,
    valid_slot: torch.Tensor,
    ring_tok: torch.Tensor,
    ptr_tok_emb: torch.Tensor,
    ptr_conv1_w: torch.Tensor,
    ptr_conv1_b: torch.Tensor,
    ptr_conv2_w: torch.Tensor,
    ptr_conv2_b: torch.Tensor,
    ptr_k_norm_w: torch.Tensor,
    ptr_k_norm_eps: float,
    tok_emb_w: torch.Tensor,
    lex_scale_logit: torch.Tensor,
    sem_scale_logit: torch.Tensor,
    ptr_scale_logit: torch.Tensor,
    cont_match_logit: torch.Tensor,
    null_bias: torch.Tensor,
    null_len_logit: torch.Tensor,
    recency_logit: torch.Tensor,
    *,
    version_id: int,
    n_cur: int,
    cur_chunk_idx: int,
    cur_byte_idx: int,
    top_k: int,
    min_byte_lag: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    res = mod.denseptr_read_step_cpu(
        ring_z_q,
        q_sem_raw.float().contiguous(),
        q_ptr_raw.float().contiguous(),
        q_sink_mod.float().contiguous(),
        k_lex,
        k_sem,
        payload_tok,
        b_slot,
        write_chunk_pos,
        write_byte_pos,
        valid_slot,
        ring_tok,
        ptr_tok_emb,
        ptr_conv1_w,
        ptr_conv1_b,
        ptr_conv2_w,
        ptr_conv2_b,
        ptr_k_norm_w,
        float(ptr_k_norm_eps),
        tok_emb_w,
        lex_scale_logit,
        sem_scale_logit,
        ptr_scale_logit,
        cont_match_logit,
        null_bias,
        null_len_logit,
        recency_logit,
        int(version_id),
        int(n_cur),
        int(cur_chunk_idx),
        int(cur_byte_idx),
        int(top_k),
        int(min_byte_lag),
    )
    return res[0], res[1], res[2], res[3], res[4]


@torch.no_grad()
def denseptr_fuse_logits_cpu(
    lm_logits: torch.Tensor,
    copy_probs: torch.Tensor,
    c_hit: torch.Tensor,
    g_copy: torch.Tensor,
    miss_logits: torch.Tensor | None,
) -> tuple[torch.Tensor, int]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    has_miss = miss_logits is not None
    ml = miss_logits.float().contiguous() if miss_logits is not None else lm_logits
    out, arg_id = mod.denseptr_fuse_logits_cpu(
        lm_logits.float().contiguous(),
        copy_probs.float().contiguous(),
        c_hit.float().contiguous(),
        g_copy.float().contiguous(),
        ml,
        has_miss,
    )
    return out, int(arg_id)


@torch.no_grad()
def rms_norm_cpu(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.rms_norm_cpu(x, w, float(eps))


@torch.no_grad()
def attnres_mix_cpu(
    hist_buf: torch.Tensor,
    hist_len: int,
    key_norm_w: torch.Tensor,
    eps: float,
    query_w: torch.Tensor,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.attnres_mix_cpu(hist_buf, int(hist_len), key_norm_w, float(eps), query_w)


@torch.no_grad()
def linear_silu_linear_cpu(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    act_mode: int = 0,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.linear_silu_linear_cpu(x, norm_w, float(eps), w1, b1, w2, b2, int(act_mode))


@torch.no_grad()
def enc_win8_step_cpu(
    tok_id: int,
    tok_emb_w: torch.Tensor,
    c_win8_ring: torch.Tensor,
    enc_norm_in_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    res = mod.enc_win8_step_cpu(int(tok_id), tok_emb_w, c_win8_ring, enc_norm_in_w, float(eps))
    return res[0], res[1], res[2]


@torch.no_grad()
def dec_fuse_prep_cpu(
    cur_z_bar: torch.Tensor,
    dechunk_norm_w: torch.Tensor,
    dechunk_eps: float,
    offset_id: int,
    byte_offset_emb_w: torch.Tensor,
    c_norm: torch.Tensor,
    dec_fuse_norm_w: torch.Tensor,
    dec_fuse_eps: float,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.dec_fuse_prep_cpu(
        cur_z_bar,
        dechunk_norm_w,
        float(dechunk_eps),
        int(offset_id),
        byte_offset_emb_w,
        c_norm,
        dec_fuse_norm_w,
        float(dec_fuse_eps),
    )


@torch.no_grad()
def dp_prep_cpu(
    h: torch.Tensor,
    h_lex: torch.Tensor,
    dp_norm_w: torch.Tensor,
    dp_norm_eps: float,
    lex_norm_w: torch.Tensor,
    lex_norm_eps: float,
    lex_logit_val: float,
    running_z_sum: torch.Tensor,
    step_count_new: int,
    ring_z: torch.Tensor,
    wq: torch.Tensor,
    bq: torch.Tensor,
    wk: torch.Tensor,
    bk: torch.Tensor,
    qk_norm_w: torch.Tensor,
    qk_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    res = mod.dp_prep_cpu(
        h,
        h_lex,
        dp_norm_w,
        float(dp_norm_eps),
        lex_norm_w,
        float(lex_norm_eps),
        float(lex_logit_val),
        running_z_sum,
        int(step_count_new),
        ring_z,
        wq,
        bq,
        wk,
        bk,
        qk_norm_w,
        float(qk_norm_eps),
    )
    return res[0], res[1], res[2]


@torch.no_grad()
def dp_step_fused_cpu(
    S_mat: torch.Tensor,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    v_t: torch.Tensor,
    beta_raw: torch.Tensor,
    alpha_raw: torch.Tensor,
    out_norm_w: torch.Tensor,
    out_norm_eps: float,
    g_out_t: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    out_t, u_mean = mod.dp_step_fused_cpu(
        S_mat,
        q_raw,
        k_raw,
        v_t,
        beta_raw,
        alpha_raw,
        out_norm_w,
        float(out_norm_eps),
        g_out_t,
    )
    return out_t, float(u_mean)


@torch.no_grad()
def tmac_gemv_fast_cpu(
    x: torch.Tensor,
    p_blk: torch.Tensor,
    sc_blk: torch.Tensor,
    bias_f32: torch.Tensor,
    out_features: int,
    in_features: int,
    k_bytes: int,
    row_aligned: bool,
    has_bias: bool,
    res_opt: torch.Tensor,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.tmac_gemv_fast_cpu(
        x,
        p_blk,
        sc_blk,
        bias_f32,
        int(out_features),
        int(in_features),
        int(k_bytes),
        bool(row_aligned),
        bool(has_bias),
        res_opt,
    )


@torch.no_grad()
def tmac_swiglu_res_cpu(
    h_in: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
    p_gu: torch.Tensor,
    sc_gu: torch.Tensor,
    b_gu: torch.Tensor,
    has_b_gu: bool,
    p_dn: torch.Tensor,
    sc_dn: torch.Tensor,
    b_dn: torch.Tensor,
    has_b_dn: bool,
    d_ff: int,
    d_model: int,
    k_gu: int,
    k_dn: int,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.tmac_swiglu_res_cpu(
        h_in,
        norm_w,
        float(norm_eps),
        p_gu,
        sc_gu,
        b_gu,
        bool(has_b_gu),
        p_dn,
        sc_dn,
        b_dn,
        bool(has_b_dn),
        int(d_ff),
        int(d_model),
        int(k_gu),
        int(k_dn),
    )


@torch.no_grad()
def attnres_push_mix_cpu(
    h_new: torch.Tensor,
    hist_buf: torch.Tensor,
    hist_norm_buf: torch.Tensor,
    k_len: int,
    key_norm_w: torch.Tensor,
    eps: float,
    query_w: torch.Tensor,
    do_mix: bool,
) -> torch.Tensor:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    return mod.attnres_push_mix_cpu(
        h_new,
        hist_buf,
        hist_norm_buf,
        int(k_len),
        key_norm_w,
        float(eps),
        query_w,
        bool(do_mix),
    )


@torch.no_grad()
def dp_layer_tmac_step_cpu(*args) -> tuple[torch.Tensor, float]:
    mod = _load_cpu_ops_ext()
    assert mod is not None
    h_out, u_mean = mod.dp_layer_tmac_step_cpu(*args)
    return h_out, float(u_mean)
