#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatMulParams { uint M, N, K, flags; float out_scale; uint _pad; };
// flags bit 0: has_bias, bit 1: fuse_silu
struct LayerNormParams { uint rows, d; float eps, res_scale; };
struct ElemParams { uint len; float scale; };
struct GluParams { uint t_len, d; };
struct DwConvParams { uint t_len, d, k_sz; int pad_left; uint has_bias, fuse_bn_silu; };
struct MhsaParams { uint t_len, d, n_heads, d_head; float scale_log2; uint att_style; int att_left, att_right; };
struct Conv2dParams { uint c_in, c_out, h_in, w_in, h_out, w_out, valid_h, _pad; };
struct RelPosParams { uint t_len, d; };

inline half q8_scale(device const uchar *blk) {
    return *(device const half *)blk;
}

inline float apply_epilogue(float v, float bias_v, float out_scale, uint flags) {
    v = (v + ((flags & 1u) != 0u ? bias_v : 0.0f)) * out_scale;
    if ((flags & 2u) != 0u) {
        v = v / (1.0f + exp(-v));
    }
    return v;
}

// ============================================================================
// High-throughput 64x64 W*X^T (M > 32) simdgroup_half8x8 -> float8x8 GEMM
// - Padded SMEM (Sa[64][36] = 4608 B, Sb[32][68] = 4352 B -> 8960 B total)
// - Cuts 647 MiB Q8_0 weight reads in HALF vs 32x32 on M=34..133!
// - Coalesced half4 global writes + fused optional SiLU epilogue.
// ============================================================================
template<typename TIn, typename TOut>
inline void q8_0_sg64_impl(
    device const TIn *X, device const uchar *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint tid, uint sid,
    threadgroup float *smem
) {
    constexpr uint SA_STRIDE = 36u;
    constexpr uint SB_STRIDE = 68u;
    threadgroup half *Sa = (threadgroup half *)smem;
    threadgroup half *Sb = Sa + 64u * SA_STRIDE;

    uint n0 = tgid.x * 64u, m0 = tgid.y * 64u, nb = p.K >> 5;
    uint sgn = (sid >> 1) * 32u, sgm = (sid & 1u) * 32u;
    simdgroup_float8x8 c[4][4];
    for (uint ni = 0; ni < 4u; ++ni)
        for (uint mi = 0; mi < 4u; ++mi)
            c[ni][mi] = simdgroup_float8x8(0.0f);

    uint r = tid >> 1, cb = (tid & 1u) << 4; // 2 adjacent lanes share 1 Q8_0 block (16 elems each)

    for (uint kb = 0; kb < nb; ++kb) {
        uint k0 = kb << 5, gn = n0 + r, gm = m0 + r;
        threadgroup half4 *sa4 = (threadgroup half4 *)(Sa + r * SA_STRIDE + cb);
        if (gn < p.N) {
            device const uchar *blk = W + (ulong(gn) * ulong(nb) + ulong(kb)) * 34ul;
            half d = q8_scale(blk);
            device const ushort *q16 = (device const ushort *)(blk + 2 + cb);
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                char2 a = as_type<char2>(q16[q * 2u]);
                char2 b = as_type<char2>(q16[q * 2u + 1u]);
                sa4[q] = half4(a.x, a.y, b.x, b.y) * d;
            }
        } else {
            sa4[0] = half4(0.0h); sa4[1] = half4(0.0h);
            sa4[2] = half4(0.0h); sa4[3] = half4(0.0h);
        }

        if (gm < p.M) {
            device const TIn *xr = X + ulong(gm) * ulong(p.K) + k0 + cb;
            #pragma unroll
            for (uint i = 0; i < 16u; ++i) Sb[(cb + i) * SB_STRIDE + r] = half(xr[i]);
        } else {
            #pragma unroll
            for (uint i = 0; i < 16u; ++i) Sb[(cb + i) * SB_STRIDE + r] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                simdgroup_load(a[ni], Sa + (sgn + ni * 8u) * SA_STRIDE + ks, SA_STRIDE);
            #pragma unroll
            for (uint mi = 0; mi < 4u; ++mi)
                simdgroup_load(b[mi], Sb + ks * SB_STRIDE + sgm + mi * 8u, SB_STRIDE);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                #pragma unroll
                for (uint mi = 0; mi < 4u; ++mi)
                    simdgroup_multiply_accumulate(c[ni][mi], a[ni], b[mi], c[ni][mi]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Two-pass 32x64 epilogue reusing 8192 B inside the 8960 B SMEM buffer.
    uint em = tid >> 3, en = (tid & 7u) << 2; // 16 M-rows x 8 groups of 4 consecutive N-cols
    for (uint nh = 0; nh < 2u; ++nh) {
        if ((sid >> 1) == nh) {
            uint local_m = (sid & 1u) * 32u;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                #pragma unroll
                for (uint mi = 0; mi < 4u; ++mi)
                    simdgroup_store(c[ni][mi], smem + (ni * 8u) * 64u + local_m + mi * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n0 + nh * 32u + en;
        bool has_b = (p.flags & 1u) != 0u;
        float b0 = (has_b && gn0 + 0u < p.N) ? bias[gn0 + 0u] : 0.0f;
        float b1 = (has_b && gn0 + 1u < p.N) ? bias[gn0 + 1u] : 0.0f;
        float b2 = (has_b && gn0 + 2u < p.N) ? bias[gn0 + 2u] : 0.0f;
        float b3 = (has_b && gn0 + 3u < p.N) ? bias[gn0 + 3u] : 0.0f;
        for (uint im = 0; im < 4u; ++im) {
            uint lm = em + im * 16u;
            uint gm = m0 + lm;
            if (gm < p.M) {
                device TOut *yr = Y + ulong(gm) * ulong(p.N) + gn0;
                float v0 = apply_epilogue(smem[(en + 0u) * 64u + lm], b0, p.out_scale, p.flags);
                float v1 = apply_epilogue(smem[(en + 1u) * 64u + lm], b1, p.out_scale, p.flags);
                float v2 = apply_epilogue(smem[(en + 2u) * 64u + lm], b2, p.out_scale, p.flags);
                float v3 = apply_epilogue(smem[(en + 3u) * 64u + lm], b3, p.out_scale, p.flags);
                if (gn0 + 4u <= p.N) {
                    yr[0] = TOut(v0); yr[1] = TOut(v1); yr[2] = TOut(v2); yr[3] = TOut(v3);
                } else {
                    if (gn0 + 0u < p.N) yr[0] = TOut(v0);
                    if (gn0 + 1u < p.N) yr[1] = TOut(v1);
                    if (gn0 + 2u < p.N) yr[2] = TOut(v2);
                }
            }
        }
        if (nh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// High-occupancy 32x64 W*X^T (8 <= M <= 32) simdgroup_half8x8 -> float8x8 GEMM
// - Padded SMEM (Sa[64][36] = 4608 B, Sb[32][36] = 2304 B -> 6912 B total)
// ============================================================================
template<typename TIn, typename TOut>
inline void q8_0_sg32x64_impl(
    device const TIn *X, device const uchar *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint tid, uint sid,
    threadgroup float *smem
) {
    constexpr uint S_STRIDE = 36u;
    threadgroup half *Sa = (threadgroup half *)smem;       // [64][36] = 4608 B
    threadgroup half *Sb = Sa + 64u * S_STRIDE;            // [32][36] = 2304 B
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u, nb = p.K >> 5;
    uint sgn = (sid >> 1) * 32u, sgm = (sid & 1u) * 16u;   // 4x2 tiles per simdgroup
    simdgroup_float8x8 c[4][2];
    for (uint ni = 0; ni < 4u; ++ni) { c[ni][0] = simdgroup_float8x8(0.0f); c[ni][1] = simdgroup_float8x8(0.0f); }

    uint rw = tid >> 1, cbw = (tid & 1u) << 4;
    uint rx = tid >> 2, cbx = (tid & 3u) << 3;

    for (uint kb = 0; kb < nb; ++kb) {
        uint k0 = kb << 5, gn = n0 + rw, gm = m0 + rx;
        threadgroup half4 *sa4 = (threadgroup half4 *)(Sa + rw * S_STRIDE + cbw);
        if (gn < p.N) {
            device const uchar *blk = W + (ulong(gn) * ulong(nb) + ulong(kb)) * 34ul;
            half d = q8_scale(blk);
            device const ushort *q16 = (device const ushort *)(blk + 2 + cbw);
            #pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                char2 a = as_type<char2>(q16[q * 2u]);
                char2 b = as_type<char2>(q16[q * 2u + 1u]);
                sa4[q] = half4(a.x, a.y, b.x, b.y) * d;
            }
        } else {
            sa4[0] = half4(0.0h); sa4[1] = half4(0.0h);
            sa4[2] = half4(0.0h); sa4[3] = half4(0.0h);
        }
        if (gm < p.M) {
            device const TIn *xr = X + ulong(gm) * ulong(p.K) + k0 + cbx;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) Sb[(cbx + i) * S_STRIDE + rx] = half(xr[i]);
        } else {
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) Sb[(cbx + i) * S_STRIDE + rx] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b0, b1;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                simdgroup_load(a[ni], Sa + (sgn + ni * 8u) * S_STRIDE + ks, S_STRIDE);
            simdgroup_load(b0, Sb + ks * S_STRIDE + sgm, S_STRIDE);
            simdgroup_load(b1, Sb + ks * S_STRIDE + sgm + 8u, S_STRIDE);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_multiply_accumulate(c[ni][0], a[ni], b0, c[ni][0]);
                simdgroup_multiply_accumulate(c[ni][1], a[ni], b1, c[ni][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Two-pass 32x32 epilogue reusing 4096 B inside the 6912 B SMEM buffer.
    uint em = tid >> 3, en = (tid & 7u) << 2;
    for (uint nh = 0; nh < 2u; ++nh) {
        if ((sid >> 1) == nh) {
            uint local_m = (sid & 1u) * 16u;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_store(c[ni][0], smem + (ni * 8u) * 32u + local_m, 32u);
                simdgroup_store(c[ni][1], smem + (ni * 8u) * 32u + local_m + 8u, 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n0 + nh * 32u + en;
        bool has_b = (p.flags & 1u) != 0u;
        float b0 = (has_b && gn0 + 0u < p.N) ? bias[gn0 + 0u] : 0.0f;
        float b1 = (has_b && gn0 + 1u < p.N) ? bias[gn0 + 1u] : 0.0f;
        float b2 = (has_b && gn0 + 2u < p.N) ? bias[gn0 + 2u] : 0.0f;
        float b3 = (has_b && gn0 + 3u < p.N) ? bias[gn0 + 3u] : 0.0f;
        for (uint im = 0; im < 2u; ++im) {
            uint lm = em + im * 16u;
            uint gm = m0 + lm;
            if (gm < p.M) {
                device TOut *yr = Y + ulong(gm) * ulong(p.N) + gn0;
                float v0 = apply_epilogue(smem[(en + 0u) * 32u + lm], b0, p.out_scale, p.flags);
                float v1 = apply_epilogue(smem[(en + 1u) * 32u + lm], b1, p.out_scale, p.flags);
                float v2 = apply_epilogue(smem[(en + 2u) * 32u + lm], b2, p.out_scale, p.flags);
                float v3 = apply_epilogue(smem[(en + 3u) * 32u + lm], b3, p.out_scale, p.flags);
                if (gn0 + 4u <= p.N) {
                    yr[0] = TOut(v0); yr[1] = TOut(v1); yr[2] = TOut(v2); yr[3] = TOut(v3);
                } else {
                    if (gn0 + 0u < p.N) yr[0] = TOut(v0);
                    if (gn0 + 1u < p.N) yr[1] = TOut(v1);
                    if (gn0 + 2u < p.N) yr[2] = TOut(v2);
                }
            }
        }
        if (nh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<typename TIn, typename TOut>
inline void f16_sg64_impl(
    device const TIn *X, device const half *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint tid, uint sid,
    threadgroup float *smem
) {
    constexpr uint SA_STRIDE = 36u;
    constexpr uint SB_STRIDE = 68u;
    threadgroup half *Sa = (threadgroup half *)smem;
    threadgroup half *Sb = Sa + 64u * SA_STRIDE;

    uint n0 = tgid.x * 64u, m0 = tgid.y * 64u;
    uint sgn = (sid >> 1) * 32u, sgm = (sid & 1u) * 32u;
    simdgroup_float8x8 c[4][4];
    for (uint ni = 0; ni < 4u; ++ni)
        for (uint mi = 0; mi < 4u; ++mi)
            c[ni][mi] = simdgroup_float8x8(0.0f);

    uint r = tid >> 1, cb = (tid & 1u) << 4;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gn = n0 + r, gm = m0 + r;
        bool full_k = (k0 + cb + 16u <= p.K);
        threadgroup half4 *sa4 = (threadgroup half4 *)(Sa + r * SA_STRIDE + cb);
        if (gn < p.N && full_k && (p.K & 3u) == 0u) {
            device const half4 *wr4 = (device const half4 *)(W + ulong(gn) * ulong(p.K) + k0 + cb);
            sa4[0] = wr4[0]; sa4[1] = wr4[1]; sa4[2] = wr4[2]; sa4[3] = wr4[3];
        } else {
            for (uint i = 0; i < 16u; ++i) {
                uint gk = k0 + cb + i;
                Sa[r * SA_STRIDE + cb + i] = (gn < p.N && gk < p.K) ? W[ulong(gn) * ulong(p.K) + gk] : half(0.0h);
            }
        }
        if (gm < p.M && full_k) {
            device const TIn *xr = X + ulong(gm) * ulong(p.K) + k0 + cb;
            #pragma unroll
            for (uint i = 0; i < 16u; ++i) Sb[(cb + i) * SB_STRIDE + r] = half(xr[i]);
        } else {
            for (uint i = 0; i < 16u; ++i) {
                uint gk = k0 + cb + i;
                Sb[(cb + i) * SB_STRIDE + r] = (gm < p.M && gk < p.K) ? half(X[ulong(gm) * ulong(p.K) + gk]) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b[4];
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                simdgroup_load(a[ni], Sa + (sgn + ni * 8u) * SA_STRIDE + ks, SA_STRIDE);
            #pragma unroll
            for (uint mi = 0; mi < 4u; ++mi)
                simdgroup_load(b[mi], Sb + ks * SB_STRIDE + sgm + mi * 8u, SB_STRIDE);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                #pragma unroll
                for (uint mi = 0; mi < 4u; ++mi)
                    simdgroup_multiply_accumulate(c[ni][mi], a[ni], b[mi], c[ni][mi]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint em = tid >> 3, en = (tid & 7u) << 2;
    for (uint nh = 0; nh < 2u; ++nh) {
        if ((sid >> 1) == nh) {
            uint local_m = (sid & 1u) * 32u;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                #pragma unroll
                for (uint mi = 0; mi < 4u; ++mi)
                    simdgroup_store(c[ni][mi], smem + (ni * 8u) * 64u + local_m + mi * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n0 + nh * 32u + en;
        bool has_b = (p.flags & 1u) != 0u;
        float b0 = (has_b && gn0 + 0u < p.N) ? bias[gn0 + 0u] : 0.0f;
        float b1 = (has_b && gn0 + 1u < p.N) ? bias[gn0 + 1u] : 0.0f;
        float b2 = (has_b && gn0 + 2u < p.N) ? bias[gn0 + 2u] : 0.0f;
        float b3 = (has_b && gn0 + 3u < p.N) ? bias[gn0 + 3u] : 0.0f;
        for (uint im = 0; im < 4u; ++im) {
            uint lm = em + im * 16u;
            uint gm = m0 + lm;
            if (gm < p.M) {
                device TOut *yr = Y + ulong(gm) * ulong(p.N) + gn0;
                float v0 = apply_epilogue(smem[(en + 0u) * 64u + lm], b0, p.out_scale, p.flags);
                float v1 = apply_epilogue(smem[(en + 1u) * 64u + lm], b1, p.out_scale, p.flags);
                float v2 = apply_epilogue(smem[(en + 2u) * 64u + lm], b2, p.out_scale, p.flags);
                float v3 = apply_epilogue(smem[(en + 3u) * 64u + lm], b3, p.out_scale, p.flags);
                if (gn0 + 4u <= p.N) {
                    yr[0] = TOut(v0); yr[1] = TOut(v1); yr[2] = TOut(v2); yr[3] = TOut(v3);
                } else {
                    if (gn0 + 0u < p.N) yr[0] = TOut(v0);
                    if (gn0 + 1u < p.N) yr[1] = TOut(v1);
                    if (gn0 + 2u < p.N) yr[2] = TOut(v2);
                }
            }
        }
        if (nh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<typename TIn, typename TOut>
inline void f16_sg32x64_impl(
    device const TIn *X, device const half *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint tid, uint sid,
    threadgroup float *smem
) {
    constexpr uint S_STRIDE = 36u;
    threadgroup half *Sa = (threadgroup half *)smem;
    threadgroup half *Sb = Sa + 64u * S_STRIDE;
    uint n0 = tgid.x * 64u, m0 = tgid.y * 32u;
    uint sgn = (sid >> 1) * 32u, sgm = (sid & 1u) * 16u;
    simdgroup_float8x8 c[4][2];
    for (uint ni = 0; ni < 4u; ++ni) { c[ni][0] = simdgroup_float8x8(0.0f); c[ni][1] = simdgroup_float8x8(0.0f); }

    uint rw = tid >> 1, cbw = (tid & 1u) << 4;
    uint rx = tid >> 2, cbx = (tid & 3u) << 3;

    for (uint k0 = 0; k0 < p.K; k0 += 32u) {
        uint gn = n0 + rw, gm = m0 + rx;
        bool full_kw = (k0 + cbw + 16u <= p.K);
        threadgroup half4 *sa4 = (threadgroup half4 *)(Sa + rw * S_STRIDE + cbw);
        if (gn < p.N && full_kw && (p.K & 3u) == 0u) {
            device const half4 *wr4 = (device const half4 *)(W + ulong(gn) * ulong(p.K) + k0 + cbw);
            sa4[0] = wr4[0]; sa4[1] = wr4[1]; sa4[2] = wr4[2]; sa4[3] = wr4[3];
        } else {
            for (uint i = 0; i < 16u; ++i) {
                uint gk = k0 + cbw + i;
                Sa[rw * S_STRIDE + cbw + i] = (gn < p.N && gk < p.K) ? W[ulong(gn) * ulong(p.K) + gk] : half(0.0h);
            }
        }
        bool full_kx = (k0 + cbx + 8u <= p.K);
        if (gm < p.M && full_kx) {
            device const TIn *xr = X + ulong(gm) * ulong(p.K) + k0 + cbx;
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) Sb[(cbx + i) * S_STRIDE + rx] = half(xr[i]);
        } else {
            for (uint i = 0; i < 8u; ++i) {
                uint gk = k0 + cbx + i;
                Sb[(cbx + i) * S_STRIDE + rx] = (gm < p.M && gk < p.K) ? half(X[ulong(gm) * ulong(p.K) + gk]) : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a[4], b0, b1;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni)
                simdgroup_load(a[ni], Sa + (sgn + ni * 8u) * S_STRIDE + ks, S_STRIDE);
            simdgroup_load(b0, Sb + ks * S_STRIDE + sgm, S_STRIDE);
            simdgroup_load(b1, Sb + ks * S_STRIDE + sgm + 8u, S_STRIDE);
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_multiply_accumulate(c[ni][0], a[ni], b0, c[ni][0]);
                simdgroup_multiply_accumulate(c[ni][1], a[ni], b1, c[ni][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint em = tid >> 3, en = (tid & 7u) << 2;
    for (uint nh = 0; nh < 2u; ++nh) {
        if ((sid >> 1) == nh) {
            uint local_m = (sid & 1u) * 16u;
            #pragma unroll
            for (uint ni = 0; ni < 4u; ++ni) {
                simdgroup_store(c[ni][0], smem + (ni * 8u) * 32u + local_m, 32u);
                simdgroup_store(c[ni][1], smem + (ni * 8u) * 32u + local_m + 8u, 32u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint gn0 = n0 + nh * 32u + en;
        bool has_b = (p.flags & 1u) != 0u;
        float b0 = (has_b && gn0 + 0u < p.N) ? bias[gn0 + 0u] : 0.0f;
        float b1 = (has_b && gn0 + 1u < p.N) ? bias[gn0 + 1u] : 0.0f;
        float b2 = (has_b && gn0 + 2u < p.N) ? bias[gn0 + 2u] : 0.0f;
        float b3 = (has_b && gn0 + 3u < p.N) ? bias[gn0 + 3u] : 0.0f;
        for (uint im = 0; im < 2u; ++im) {
            uint lm = em + im * 16u;
            uint gm = m0 + lm;
            if (gm < p.M) {
                device TOut *yr = Y + ulong(gm) * ulong(p.N) + gn0;
                float v0 = apply_epilogue(smem[(en + 0u) * 32u + lm], b0, p.out_scale, p.flags);
                float v1 = apply_epilogue(smem[(en + 1u) * 32u + lm], b1, p.out_scale, p.flags);
                float v2 = apply_epilogue(smem[(en + 2u) * 32u + lm], b2, p.out_scale, p.flags);
                float v3 = apply_epilogue(smem[(en + 3u) * 32u + lm], b3, p.out_scale, p.flags);
                if (gn0 + 4u <= p.N) {
                    yr[0] = TOut(v0); yr[1] = TOut(v1); yr[2] = TOut(v2); yr[3] = TOut(v3);
                } else {
                    if (gn0 + 0u < p.N) yr[0] = TOut(v0);
                    if (gn0 + 1u < p.N) yr[1] = TOut(v1);
                    if (gn0 + 2u < p.N) yr[2] = TOut(v2);
                }
            }
        }
        if (nh == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q8_0_matmul_sg64_h16(
    device const half *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[2240]; q8_0_sg64_impl<half, half>(X, W, bias, Y, p, tgid, tid, sid, smem); }

kernel void q8_0_matmul_sg32_h16(
    device const half *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[1728]; q8_0_sg32x64_impl<half, half>(X, W, bias, Y, p, tgid, tid, sid, smem); }

kernel void q8_0_matmul_sg_f32(
    device const float *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[1728]; q8_0_sg32x64_impl<float, float>(X, W, bias, Y, p, tgid, tid, sid, smem); }

kernel void f16_matmul_sg64_h16(
    device const half *X [[buffer(0)]], device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[2240]; f16_sg64_impl<half, half>(X, W, bias, Y, p, tgid, tid, sid, smem); }

kernel void f16_matmul_sg32_h16(
    device const half *X [[buffer(0)]], device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[1728]; f16_sg32x64_impl<half, half>(X, W, bias, Y, p, tgid, tid, sid, smem); }

kernel void f16_matmul_sg_f32(
    device const float *X [[buffer(0)]], device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { alignas(16) threadgroup float smem[1728]; f16_sg32x64_impl<float, float>(X, W, bias, Y, p, tgid, tid, sid, smem); }

// 3-way fused QKV Q8_0 dispatch (grid.z == 3 -> 1 launch instead of 3, keeps ws.norm L2-hot)
kernel void q8_0_qkv_sg64_h16(
    device const half *X [[buffer(0)]],
    device const uchar *Wq [[buffer(1)]], device const uchar *Wk [[buffer(2)]], device const uchar *Wv [[buffer(3)]],
    device const float *bq [[buffer(4)]], device const float *bk [[buffer(5)]], device const float *bv [[buffer(6)]],
    device half *Q [[buffer(7)]], device half *K [[buffer(8)]], device half *V [[buffer(9)]],
    constant MatMulParams &p [[buffer(10)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float smem[2240];
    device const uchar *W = (tgid.z == 0u) ? Wq : ((tgid.z == 1u) ? Wk : Wv);
    device const float *b = (tgid.z == 0u) ? bq : ((tgid.z == 1u) ? bk : bv);
    device half *Y = (tgid.z == 0u) ? Q : ((tgid.z == 1u) ? K : V);
    q8_0_sg64_impl<half, half>(X, W, b, Y, p, tgid, tid, sid, smem);
}

kernel void q8_0_qkv_sg32_h16(
    device const half *X [[buffer(0)]],
    device const uchar *Wq [[buffer(1)]], device const uchar *Wk [[buffer(2)]], device const uchar *Wv [[buffer(3)]],
    device const float *bq [[buffer(4)]], device const float *bk [[buffer(5)]], device const float *bv [[buffer(6)]],
    device half *Q [[buffer(7)]], device half *K [[buffer(8)]], device half *V [[buffer(9)]],
    constant MatMulParams &p [[buffer(10)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) {
    alignas(16) threadgroup float smem[1728];
    device const uchar *W = (tgid.z == 0u) ? Wq : ((tgid.z == 1u) ? Wk : Wv);
    device const float *b = (tgid.z == 0u) ? bq : ((tgid.z == 1u) ? bk : bv);
    device half *Y = (tgid.z == 0u) ? Q : ((tgid.z == 1u) ? K : V);
    q8_0_sg32x64_impl<half, half>(X, W, b, Y, p, tgid, tid, sid, smem);
}

template<typename TIn, typename TOut>
inline void q8_0_mv_impl(
    device const TIn *X, device const uchar *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint lane, uint sid
) {
    uint n = tgid.x * 4u + sid, m = tgid.y;
    if (n >= p.N || m >= p.M) return;
    uint nb = p.K >> 5;
    device const uchar *wr = W + ulong(n) * ulong(nb) * 34ul;
    device const TIn *xr = X + ulong(m) * ulong(p.K);
    float sum = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar *blk = wr + ulong(b) * 34ul;
        float d = float(q8_scale(blk));
        device const char *qs = (device const char *)(blk + 2);
        uint ko = b << 5;
        float a = 0.0f;
        for (uint i = 0; i < 32u; i += 4u)
            a += float(qs[i]) * float(xr[ko+i]) + float(qs[i+1]) * float(xr[ko+i+1])
               + float(qs[i+2]) * float(xr[ko+i+2]) + float(qs[i+3]) * float(xr[ko+i+3]);
        sum += d * a;
    }
    sum = simd_sum(sum);
    if (lane == 0u) {
        float bv = ((p.flags & 1u) != 0u) ? bias[n] : 0.0f;
        Y[ulong(m) * ulong(p.N) + n] = TOut(apply_epilogue(sum, bv, p.out_scale, p.flags));
    }
}

kernel void q8_0_matvec(
    device const float *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { q8_0_mv_impl<float, float>(X, W, bias, Y, p, tgid, lane, sid); }

kernel void q8_0_matvec_h16(
    device const half *X [[buffer(0)]], device const uchar *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { q8_0_mv_impl<half, half>(X, W, bias, Y, p, tgid, lane, sid); }

template<typename TIn, typename TW, typename TOut>
inline void dense_mv_impl(
    device const TIn *X, device const TW *W, device const float *bias, device TOut *Y,
    constant MatMulParams &p, uint3 tgid, uint lane, uint sid
) {
    uint n = tgid.x * 4u + sid, m = tgid.y;
    if (n >= p.N || m >= p.M) return;
    device const TIn *xr = X + ulong(m) * ulong(p.K);
    device const TW *wr = W + ulong(n) * ulong(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) acc += float(xr[k]) * float(wr[k]);
    acc = simd_sum(acc);
    if (lane == 0u) {
        float bv = ((p.flags & 1u) != 0u) ? bias[n] : 0.0f;
        Y[ulong(m) * ulong(p.N) + n] = TOut(apply_epilogue(acc, bv, p.out_scale, p.flags));
    }
}

kernel void f16_matvec(
    device const float *X [[buffer(0)]], device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { dense_mv_impl<float, half, float>(X, W, bias, Y, p, tgid, lane, sid); }

kernel void f16_matvec_h16(
    device const half *X [[buffer(0)]], device const half *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { dense_mv_impl<half, half, half>(X, W, bias, Y, p, tgid, lane, sid); }

kernel void f32_matmul(
    device const float *X [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device float *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { dense_mv_impl<float, float, float>(X, W, bias, Y, p, tgid, lane, sid); }

kernel void f32_matmul_h16(
    device const half *X [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]], device half *Y [[buffer(3)]],
    constant MatMulParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) { dense_mv_impl<half, float, half>(X, W, bias, Y, p, tgid, lane, sid); }

// ============================================================================
// GPU Relative Sinusoidal Positional Encoding (directly to FP16 workspace)
// ============================================================================
kernel void build_rel_pos_h16(
    device half *out [[buffer(0)]], constant RelPosParams &p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x, idx = gid.y;
    uint half_d = p.d >> 1;
    uint pos_len = 2u * p.t_len - 1u;
    if (i >= half_d || idx >= pos_len) return;
    float pos = float(int(p.t_len) - 1 - int(idx));
    float div_term = exp(-float(2u * i) * 9.210340371976184f / float(p.d));
    float angle = pos * div_term;
    ulong base = ulong(idx) * ulong(p.d) + ulong(2u * i);
    out[base] = half(sin(angle));
    out[base + 1ul] = half(cos(angle));
}

// ============================================================================
// GPU Pre-Encode Conv2d Subsampling (8x dw_striding, FP32 precision -> half flat)
// ============================================================================
kernel void conv2d_k3_s2_p1_relu(
    device const float *inp [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]], device float *out [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x, oh = gid.y, oc = gid.z;
    if (ow >= p.w_out || oh >= p.h_out || oc >= p.c_out) return;
    ulong dst_idx = (ulong(oc) * ulong(p.h_out) + oh) * ulong(p.w_out) + ow;
    if (oh >= p.valid_h) { out[dst_idx] = 0.0f; return; }
    int ih0 = int(oh * 2u) - 1, iw0 = int(ow * 2u) - 1;
    float acc = B[oc];
    for (uint ic = 0; ic < p.c_in; ++ic) {
        ulong wb = ulong(oc * p.c_in + ic) * 9ul;
        ulong ib = ulong(ic) * ulong(p.h_in) * ulong(p.w_in);
        for (int kh = 0; kh < 3; ++kh) {
            int ih = ih0 + kh;
            if (ih < 0 || uint(ih) >= p.h_in) continue;
            for (int kw = 0; kw < 3; ++kw) {
                int iw = iw0 + kw;
                if (iw < 0 || uint(iw) >= p.w_in) continue;
                acc += inp[ib + ulong(ih) * ulong(p.w_in) + uint(iw)] * W[wb + uint(kh) * 3u + uint(kw)];
            }
        }
    }
    out[dst_idx] = max(acc, 0.0f);
}

kernel void conv2d_dw_k3_s2_p1(
    device const float *inp [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]], device float *out [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]], uint3 gid [[thread_position_in_grid]]
) {
    uint ow = gid.x, oh = gid.y, c = gid.z;
    if (ow >= p.w_out || oh >= p.h_out || c >= p.c_out) return;
    int ih0 = int(oh * 2u) - 1, iw0 = int(ow * 2u) - 1;
    float acc = B[c];
    ulong wb = ulong(c) * 9ul, ib = ulong(c) * ulong(p.h_in) * ulong(p.w_in);
    for (int kh = 0; kh < 3; ++kh) {
        int ih = ih0 + kh;
        if (ih < 0 || uint(ih) >= p.h_in) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int iw = iw0 + kw;
            if (iw < 0 || uint(iw) >= p.w_in) continue;
            acc += inp[ib + ulong(ih) * ulong(p.w_in) + uint(iw)] * W[wb + uint(kh) * 3u + uint(kw)];
        }
    }
    out[(ulong(c) * ulong(p.h_out) + oh) * ulong(p.w_out) + ow] = acc;
}

// 32x32 simdgroup_float8x8 pointwise 1x1 conv + ReLU + tail mask
kernel void conv2d_pw_1x1_relu(
    device const float *inp [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]], device float *out [[buffer(3)]],
    constant Conv2dParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float s_w[32][36];
    threadgroup float s_in[32][36];
    ulong hw = ulong(p.h_out) * ulong(p.w_out);
    ulong valid_hw = ulong(p.valid_h) * ulong(p.w_out);
    ulong pix0 = ulong(tgid.x) * 32ul;
    uint oc0 = tgid.y * 32u;
    uint sgo = (sid >> 1) * 16u, sgp = (sid & 1u) * 16u;
    simdgroup_float8x8 c00(0.0f), c01(0.0f), c10(0.0f), c11(0.0f);

    uint r = tid >> 2, cb = (tid & 3u) << 3;
    for (uint ic0 = 0; ic0 < p.c_in; ic0 += 32u) {
        uint oc = oc0 + r;
        uint ic_row = ic0 + r;
        for (uint i = 0; i < 8u; ++i) {
            uint ic_w = ic0 + cb + i;
            s_w[r][cb + i] = (oc < p.c_out && ic_w < p.c_in) ? W[ulong(oc) * ulong(p.c_in) + ic_w] : 0.0f;
            ulong pix = pix0 + ulong(cb + i);
            s_in[r][cb + i] = (ic_row < p.c_in && pix < valid_hw) ? inp[ulong(ic_row) * hw + pix] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &s_w[sgo][ks], 36u);
            simdgroup_load(a1, &s_w[sgo + 8u][ks], 36u);
            simdgroup_load(b0, &s_in[ks][sgp], 36u);
            simdgroup_load(b1, &s_in[ks][sgp + 8u], 36u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00, &s_w[sgo][sgp], 36u);
    simdgroup_store(c01, &s_w[sgo][sgp + 8u], 36u);
    simdgroup_store(c10, &s_w[sgo + 8u][sgp], 36u);
    simdgroup_store(c11, &s_w[sgo + 8u][sgp + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint oc = oc0 + r;
    if (oc < p.c_out) {
        float bv = B[oc];
        for (uint i = 0; i < 8u; ++i) {
            ulong pix = pix0 + ulong(cb + i);
            if (pix < hw) {
                out[ulong(oc) * hw + pix] = (pix < valid_hw) ? max(s_w[r][cb + i] + bv, 0.0f) : 0.0f;
            }
        }
    }
}

kernel void pre_encode_flatten_h16(
    device const float *inp [[buffer(0)]], device half *out [[buffer(1)]],
    constant Conv2dParams &p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]
) {
    uint f = gid.x, c = gid.y, t = gid.z;
    if (f >= p.w_out || c >= p.c_out || t >= p.valid_h) return;
    float v = inp[(ulong(c) * ulong(p.h_out) + t) * ulong(p.w_out) + f];
    out[ulong(t) * ulong(p.c_out * p.w_out) + ulong(c) * ulong(p.w_out) + f] = half(v);
}

// ============================================================================
// FP16-activation Conformer kernels (FP32 internal accumulation)
// ============================================================================
kernel void layernorm_h16(
    device const half *X [[buffer(0)]], device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]], device half *Y [[buffer(3)]],
    constant LayerNormParams &p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device const half *xr = X + ulong(tgid) * ulong(p.d);
    device half *yr = Y + ulong(tgid) * ulong(p.d);
    threadgroup float sbuf[4];
    if (p.d == 1024u) {
        device const half4 *x4 = (device const half4 *)xr;
        device const float4 *w4 = (device const float4 *)W;
        device const float4 *b4 = (device const float4 *)B;
        device half4 *y4 = (device half4 *)yr;
        float4 v0 = float4(x4[tid]);
        float4 v1 = float4(x4[tid + 128u]);
        float s = simd_sum((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w));
        if (lane == 0u) sbuf[sid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) * (1.0f / 1024.0f);
        float4 d0 = v0 - mean, d1 = v1 - mean;
        float v = simd_sum(dot(d0, d0) + dot(d1, d1));
        if (lane == 0u) sbuf[sid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = rsqrt((sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) * (1.0f / 1024.0f) + p.eps);
        y4[tid] = half4(d0 * inv_std * w4[tid] + b4[tid]);
        y4[tid + 128u] = half4(d1 * inv_std * w4[tid + 128u] + b4[tid + 128u]);
        return;
    }
    float s = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) s += float(xr[i]);
    s = simd_sum(s);
    if (lane == 0u) sbuf[sid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / float(p.d);
    float v = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) { float d = float(xr[i]) - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0u) sbuf[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / float(p.d) + p.eps);
    for (uint i = tid; i < p.d; i += 128u) yr[i] = half((float(xr[i]) - mean) * inv_std * W[i] + B[i]);
}

// Fused X += res_scale * R; Y = LayerNorm(X, W, B) — eliminates 96 dispatches/utterance!
kernel void add_layernorm_h16(
    device half *X [[buffer(0)]], device const half *R [[buffer(1)]],
    device const float *W [[buffer(2)]], device const float *B [[buffer(3)]],
    device half *Y [[buffer(4)]], constant LayerNormParams &p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sid [[simdgroup_index_in_threadgroup]]
) {
    if (tgid >= p.rows) return;
    device half *xr = X + ulong(tgid) * ulong(p.d);
    device const half *rr = R + ulong(tgid) * ulong(p.d);
    device half *yr = Y + ulong(tgid) * ulong(p.d);
    threadgroup float sbuf[4];
    if (p.d == 1024u) {
        device half4 *x4 = (device half4 *)xr;
        device const half4 *r4 = (device const half4 *)rr;
        device const float4 *w4 = (device const float4 *)W;
        device const float4 *b4 = (device const float4 *)B;
        device half4 *y4 = (device half4 *)yr;
        float4 v0 = float4(x4[tid]) + p.res_scale * float4(r4[tid]);
        float4 v1 = float4(x4[tid + 128u]) + p.res_scale * float4(r4[tid + 128u]);
        x4[tid] = half4(v0);
        x4[tid + 128u] = half4(v1);
        float s = simd_sum((v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w));
        if (lane == 0u) sbuf[sid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) * (1.0f / 1024.0f);
        float4 d0 = v0 - mean, d1 = v1 - mean;
        float v = simd_sum(dot(d0, d0) + dot(d1, d1));
        if (lane == 0u) sbuf[sid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = rsqrt((sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) * (1.0f / 1024.0f) + p.eps);
        y4[tid] = half4(d0 * inv_std * w4[tid] + b4[tid]);
        y4[tid + 128u] = half4(d1 * inv_std * w4[tid + 128u] + b4[tid + 128u]);
        return;
    }
    float s = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) {
        float nv = float(xr[i]) + p.res_scale * float(rr[i]);
        xr[i] = half(nv);
        s += nv;
    }
    s = simd_sum(s);
    if (lane == 0u) sbuf[sid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / float(p.d);
    float v = 0.0f;
    for (uint i = tid; i < p.d; i += 128u) { float d = float(xr[i]) - mean; v += d * d; }
    v = simd_sum(v);
    if (lane == 0u) sbuf[sid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt((sbuf[0] + sbuf[1] + sbuf[2] + sbuf[3]) / float(p.d) + p.eps);
    for (uint i = tid; i < p.d; i += 128u) yr[i] = half((float(xr[i]) - mean) * inv_std * W[i] + B[i]);
}

kernel void silu_inplace_h16(
    device half *X [[buffer(0)]], constant ElemParams &p [[buffer(1)]], uint gid [[thread_position_in_grid]]
) {
    uint base = gid * 4u;
    if (base + 4u <= p.len) {
        device half4 *x4 = (device half4 *)(X + base);
        float4 v = float4(*x4);
        *x4 = half4(v / (1.0f + exp(-v)));
    } else {
        for (uint i = base; i < min(base + 4u, p.len); ++i) {
            float v = float(X[i]);
            X[i] = half(v / (1.0f + exp(-v)));
        }
    }
}

// 2D-grid GLU (zero integer div/mod per thread)
kernel void glu_h16(
    device const half *src [[buffer(0)]], device half *dst [[buffer(1)]],
    constant GluParams &p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x * 4u, t = gid.y;
    if (c >= p.d || t >= p.t_len) return;
    device const half *row = src + ulong(t) * ulong(2u * p.d);
    device half *out_row = dst + ulong(t) * ulong(p.d);
    if ((p.d & 3u) == 0u && c + 4u <= p.d) {
        float4 a = float4(*(device const half4 *)(row + c));
        float4 b = float4(*(device const half4 *)(row + c + p.d));
        *(device half4 *)(out_row + c) = half4(a / (1.0f + exp(-b)));
    } else {
        for (uint i = c; i < min(c + 4u, p.d); ++i) {
            out_row[i] = half(float(row[i]) / (1.0f + exp(-float(row[i + p.d]))));
        }
    }
}

// 2D-grid depthwise conv1d + fused BN + SiLU with coalesced [k_sz, d] weight layout
kernel void dw_conv1d_bn_silu_h16(
    device const half *src [[buffer(0)]], device const float *dw_w [[buffer(1)]],
    device const float *dw_b [[buffer(2)]], device const float *bn_s [[buffer(3)]],
    device const float *bn_b [[buffer(4)]], device half *dst [[buffer(5)]],
    constant DwConvParams &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= p.d || t >= p.t_len) return;
    float acc = (p.has_bias != 0u) ? dw_b[c] : 0.0f;
    for (uint ki = 0; ki < p.k_sz; ++ki) {
        int st = int(t) + int(ki) - p.pad_left;
        if (st >= 0 && st < int(p.t_len)) {
            acc += float(src[ulong(st) * ulong(p.d) + c]) * dw_w[ulong(ki) * ulong(p.d) + c];
        }
    }
    ulong dst_idx = ulong(t) * ulong(p.d) + c;
    if (p.fuse_bn_silu != 0u) {
        float y = acc * bn_s[c] + bn_b[c];
        dst[dst_idx] = half(y / (1.0f + exp(-y)));
    } else {
        dst[dst_idx] = half(acc);
    }
}

inline void mhsa_bounds(uint qt, constant MhsaParams &p, thread uint &kt_lo, thread uint &kt_hi) {
    kt_lo = 0u; kt_hi = p.t_len;
    if (p.att_style == 0u) {
        if (p.att_left >= 0 && int(qt) > p.att_left) kt_lo = uint(int(qt) - p.att_left);
        if (p.att_right >= 0) kt_hi = min(p.t_len, uint(int(qt) + p.att_right + 1));
    } else {
        uint chunk = uint(max(p.att_right + 1, 1));
        uint lc = uint(max(p.att_left, 0)) / chunk;
        uint qc = qt / chunk;
        uint kc_lo = (qc > lc) ? (qc - lc) : 0u;
        kt_lo = kc_lo * chunk;
        kt_hi = min(p.t_len, (qc + 1u) * chunk);
    }
}

// 2-query-per-simdgroup (BQ=2) exp2-accelerated relative-position MHSA
kernel void rel_pos_mhsa_fused_h16(
    device const half *Q [[buffer(0)]], device const half *K [[buffer(1)]],
    device const half *V [[buffer(2)]], device const half *P [[buffer(3)]],
    device const float *bias_u [[buffer(4)]], device const float *bias_v [[buffer(5)]],
    device half *out [[buffer(6)]], constant MhsaParams &p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    uint qt0 = tgid.x * 2u, head = tgid.y;
    if (qt0 >= p.t_len || head >= p.n_heads) return;
    uint hoff = head * p.d_head;

    if (p.d_head == 128u) {
        bool has1 = (qt0 + 1u) < p.t_len;
        uint qt1 = has1 ? (qt0 + 1u) : qt0;
        uint lo0, hi0, lo1, hi1;
        mhsa_bounds(qt0, p, lo0, hi0);
        mhsa_bounds(qt1, p, lo1, hi1);
        uint k_lo = has1 ? min(lo0, lo1) : lo0;
        uint k_hi = has1 ? max(hi0, hi1) : hi0;

        float4 bu = ((device const float4 *)(bias_u + hoff))[lane];
        float4 bv = ((device const float4 *)(bias_v + hoff))[lane];
        float4 q0 = float4(((device const half4 *)(Q + ulong(qt0) * ulong(p.d) + hoff))[lane]);
        float4 qu0 = q0 + bu, qv0 = q0 + bv, acc0 = float4(0.0f);
        float4 q1 = has1 ? float4(((device const half4 *)(Q + ulong(qt1) * ulong(p.d) + hoff))[lane]) : float4(0.0f);
        float4 qu1 = q1 + bu, qv1 = q1 + bv, acc1 = float4(0.0f);

        float m0 = -INFINITY, l0 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f;
        ulong p_base0 = ulong(p.t_len - 1u) - ulong(qt0);
        ulong p_base1 = ulong(p.t_len - 1u) - ulong(qt1);

        for (uint kt = k_lo; kt < k_hi; ++kt) {
            float4 kv = float4(((device const half4 *)(K + ulong(kt) * ulong(p.d) + hoff))[lane]);
            float4 vv = float4(((device const half4 *)(V + ulong(kt) * ulong(p.d) + hoff))[lane]);

            if (kt >= lo0 && kt < hi0) {
                float4 pv0 = float4(((device const half4 *)(P + (p_base0 + ulong(kt)) * ulong(p.d) + hoff))[lane]);
                float s0 = simd_sum(dot(qu0, kv) + dot(qv0, pv0)) * p.scale_log2;
                if (l0 == 0.0f) {
                    m0 = s0; l0 = 1.0f; acc0 = vv;
                } else {
                    float m_new = max(m0, s0);
                    float a = exp2(m0 - m_new), b = exp2(s0 - m_new);
                    l0 = l0 * a + b; m0 = m_new;
                    acc0 = acc0 * a + b * vv;
                }
            }
            if (has1 && kt >= lo1 && kt < hi1) {
                float4 pv1 = float4(((device const half4 *)(P + (p_base1 + ulong(kt)) * ulong(p.d) + hoff))[lane]);
                float s1 = simd_sum(dot(qu1, kv) + dot(qv1, pv1)) * p.scale_log2;
                if (l1 == 0.0f) {
                    m1 = s1; l1 = 1.0f; acc1 = vv;
                } else {
                    float m_new = max(m1, s1);
                    float a = exp2(m1 - m_new), b = exp2(s1 - m_new);
                    l1 = l1 * a + b; m1 = m_new;
                    acc1 = acc1 * a + b * vv;
                }
            }
        }
        bool v0 = (l0 > 0.0f && isfinite(m0) && isfinite(l0));
        ((device half4 *)(out + ulong(qt0) * ulong(p.d) + hoff))[lane] = v0 ? half4(acc0 / l0) : half4(0.0h);
        if (has1) {
            bool v1 = (l1 > 0.0f && isfinite(m1) && isfinite(l1));
            ((device half4 *)(out + ulong(qt1) * ulong(p.d) + hoff))[lane] = v1 ? half4(acc1 / l1) : half4(0.0h);
        }
        return;
    }

    // Generic d_head <= 256 fallback (handles qt0 and qt0+1 sequentially).
    for (uint q_off = 0; q_off < 2u; ++q_off) {
        uint qt = qt0 + q_off;
        if (qt >= p.t_len) break;
        uint kt_lo, kt_hi;
        mhsa_bounds(qt, p, kt_lo, kt_hi);
        device const half *q_row = Q + ulong(qt) * ulong(p.d) + hoff;
        device const float *bu = bias_u + hoff, *bv = bias_v + hoff;
        float qu[8], qv[8], acc[8];
        uint n_reg = (p.d_head + 31u) >> 5;
        for (uint r = 0; r < n_reg; ++r) {
            uint i = lane + (r << 5);
            if (i < p.d_head) {
                float qval = float(q_row[i]);
                qu[r] = qval + bu[i]; qv[r] = qval + bv[i];
            } else { qu[r] = 0.0f; qv[r] = 0.0f; }
            acc[r] = 0.0f;
        }
        float m_i = -INFINITY, l_i = 0.0f;
        for (uint kt = kt_lo; kt < kt_hi; ++kt) {
            device const half *k_row = K + ulong(kt) * ulong(p.d) + hoff;
            device const half *p_row = P + ulong((p.t_len - 1u) + kt - qt) * ulong(p.d) + hoff;
            float dot_s = 0.0f;
            for (uint r = 0; r < n_reg; ++r) {
                uint i = lane + (r << 5);
                if (i < p.d_head) dot_s += qu[r] * float(k_row[i]) + qv[r] * float(p_row[i]);
            }
            float s = simd_sum(dot_s) * p.scale_log2;
            float m_new = max(m_i, s);
            float alpha = (l_i > 0.0f) ? exp2(m_i - m_new) : 0.0f;
            float beta = exp2(s - m_new);
            l_i = l_i * alpha + beta;
            m_i = m_new;
            device const half *v_row = V + ulong(kt) * ulong(p.d) + hoff;
            for (uint r = 0; r < n_reg; ++r) {
                uint i = lane + (r << 5);
                if (i < p.d_head) acc[r] = acc[r] * alpha + beta * float(v_row[i]);
            }
        }
        device half *out_row = out + ulong(qt) * ulong(p.d) + hoff;
        bool valid = (l_i > 0.0f && isfinite(m_i) && isfinite(l_i));
        float inv_l = valid ? (1.0f / l_i) : 0.0f;
        for (uint r = 0; r < n_reg; ++r) {
            uint i = lane + (r << 5);
            if (i < p.d_head) out_row[i] = valid ? half(acc[r] * inv_l) : half(0.0h);
        }
    }
}
