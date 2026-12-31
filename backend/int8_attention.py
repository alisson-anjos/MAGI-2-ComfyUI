"""Clean-room Triton INT8 FlashAttention for MAGI-2 GQA with exact per-head learned sinks.

Runs Q@K in INT8xINT8 Tensor Cores and P@V in INT8xINT8 (or FP16) Tensor Cores with
exact per-head softmax sink initialization (no dummy key padding, no external installs).
Supports arbitrary query/key lengths (including long-video local windows) and GQA.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except Exception:
    triton = None

_LOG2E = 1.4426950408889634


if triton is not None:

    @triton.jit
    def _quant_blocks_int8_kernel(
        X,
        Out,
        Scale,
        S,
        stride_xs,
        stride_xh,
        stride_oh,
        stride_os,
        N_BLK,
        BLOCK_M: tl.constexpr,
        D: tl.constexpr,
    ):
        """Quantize [S, H, D] into [H, S_pad, D] INT8 with one FP32 scale per BLOCK_M rows."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_m = pid_b * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, D)
        ok = offs_m < S
        x = tl.load(
            X + offs_m[:, None].to(tl.int64) * stride_xs + pid_h.to(tl.int64) * stride_xh + offs_d[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        amax = tl.max(tl.abs(x))
        scale = tl.maximum(amax, 1e-12) / 127.0
        q = libdevice.rint(x / scale).to(tl.int8)
        tl.store(
            Out + pid_h.to(tl.int64) * stride_oh + offs_m[:, None].to(tl.int64) * stride_os + offs_d[None, :],
            q,
        )
        tl.store(Scale + pid_h * N_BLK + pid_b, scale)

    @triton.jit
    def _quant_v_per_channel_int8_kernel(
        V,
        Out,
        Scale,
        S,
        stride_vs,
        stride_vg,
        stride_og,
        stride_os,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
    ):
        """Quantize V [S, G, D] -> [G, S_pad, D] INT8 using per-channel scale [G, D]."""
        pid_b = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)
        ok = offs_n < S
        inv_sc = 1.0 / tl.load(Scale + pid_g * D + offs_d)
        v = tl.load(
            V + offs_n[:, None].to(tl.int64) * stride_vs + pid_g.to(tl.int64) * stride_vg + offs_d[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        q = libdevice.rint(v * inv_sc[None, :]).to(tl.int8)
        tl.store(
            Out + pid_g.to(tl.int64) * stride_og + offs_n[:, None].to(tl.int64) * stride_os + offs_d[None, :],
            q,
        )

    @triton.jit
    def _int8_attn_s8s8_kernel(
        Q,
        K,
        V,
        SQ,
        SK,
        SV,
        Sinks,
        Out,
        S_q,
        S_k,
        stride_qh,
        stride_qs,
        stride_kg,
        stride_ks,
        stride_vg,
        stride_vs,
        stride_os,
        stride_oh,
        N_QBLK,
        N_KBLK,
        REPEAT: tl.constexpr,
        SM_SCALE_LOG2: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        D: tl.constexpr,
    ):
        """INT8xINT8 Q@K + INT8xINT8 P@V FlashAttention with exact per-head learned sinks."""
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_g = pid_h // REPEAT

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n_base = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, D)

        q = tl.load(Q + pid_h.to(tl.int64) * stride_qh + offs_m[:, None].to(tl.int64) * stride_qs + offs_d[None, :])
        sq = tl.load(SQ + pid_h * N_QBLK + pid_m) * SM_SCALE_LOG2

        # Exact learned sink initialization: exp(sink) contributes 1.0 at m_i = sink * log2(e)
        sink_log2 = tl.load(Sinks + pid_h).to(tl.float32) * 1.4426950408889634
        m_i = tl.full((BLOCK_M,), sink_log2, dtype=tl.float32)
        l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        k_base = K + pid_g.to(tl.int64) * stride_kg
        v_base = V + pid_g.to(tl.int64) * stride_vg
        sk_base = SK + pid_g * N_KBLK

        for kb in range(0, N_KBLK):
            offs_n = kb * BLOCK_N + offs_n_base
            k = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_ks + offs_d[None, :])
            sk = tl.load(sk_base + kb)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (sq * sk)
            if kb == N_KBLK - 1:
                qk = tl.where(offs_n[None, :] < S_k, qk, -1e9)

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)

            # Softmax probabilities p in [0, 1] map to [0, 127] in signed int8
            p_i8 = libdevice.rint(p * 127.0).to(tl.int8)
            v = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_vs + offs_d[None, :])
            pv = tl.dot(p_i8, v, out_dtype=tl.int32).to(tl.float32)
            acc = acc * alpha[:, None] + pv
            m_i = m_new

        sv = tl.load(SV + pid_g * D + offs_d)
        out = acc * (sv[None, :] / (127.0 * l_i[:, None]))
        ok_m = offs_m < S_q
        tl.store(
            Out + offs_m[:, None].to(tl.int64) * stride_os + pid_h.to(tl.int64) * stride_oh + offs_d[None, :],
            out.to(Out.dtype.element_ty),
            mask=ok_m[:, None],
        )


def usable(device: torch.device) -> bool:
    if getattr(torch.version, "hip", None):
        return False
    return triton is not None and device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 0)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    sinks: Tensor,
    valid: int,
    rows: int | None = None,
    out: Tensor | None = None,
    block_m: int = 128,
    block_n: int = 64,
) -> Tensor:
    """Clean-room INT8 GQA attention with exact learned sinks on MAGI-2 [S, H, D] layout."""
    if not usable(q.device):
        raise RuntimeError("INT8 Attention requires an NVIDIA sm_80+ GPU with Triton installed.")
    _, heads, dim = q.shape
    _, kv_heads, _ = k.shape
    if heads % kv_heads or dim not in (64, 128):
        raise ValueError(f"Unsupported GQA dims for INT8 Attention: H={heads}, G={kv_heads}, D={dim}")
    s_q = valid if rows is None else int(rows)
    s_k = int(valid)
    repeat = heads // kv_heads
    n_qblk = (s_q + block_m - 1) // block_m
    n_kblk = (s_k + block_n - 1) // block_n
    sq_pad = n_qblk * block_m
    sk_pad = n_kblk * block_n

    q_i8 = torch.empty((heads, sq_pad, dim), dtype=torch.int8, device=q.device)
    sq = torch.empty((heads, n_qblk), dtype=torch.float32, device=q.device)
    _quant_blocks_int8_kernel[(n_qblk, heads)](
        q, q_i8, sq, s_q, q.stride(0), q.stride(1), q_i8.stride(0), q_i8.stride(1),
        n_qblk, BLOCK_M=block_m, D=dim, num_warps=4,
    )

    k_i8 = torch.empty((kv_heads, sk_pad, dim), dtype=torch.int8, device=k.device)
    sk = torch.empty((kv_heads, n_kblk), dtype=torch.float32, device=k.device)
    _quant_blocks_int8_kernel[(n_kblk, kv_heads)](
        k, k_i8, sk, s_k, k.stride(0), k.stride(1), k_i8.stride(0), k_i8.stride(1),
        n_kblk, BLOCK_M=block_n, D=dim, num_warps=4,
    )

    sv = (v[:s_k].abs().amax(dim=0).float().clamp(min=1e-12) / 127.0).contiguous()
    v_i8 = torch.empty((kv_heads, sk_pad, dim), dtype=torch.int8, device=v.device)
    _quant_v_per_channel_int8_kernel[(n_kblk, kv_heads)](
        v, v_i8, sv, s_k, v.stride(0), v.stride(1), v_i8.stride(0), v_i8.stride(1),
        BLOCK_N=block_n, D=dim, num_warps=4,
    )

    result = torch.empty_like(q) if out is None else out
    if s_q < result.shape[0]:
        result[s_q:].zero_()

    _int8_attn_s8s8_kernel[(n_qblk, heads)](
        q_i8,
        k_i8,
        v_i8,
        sq,
        sk,
        sv,
        sinks.float().contiguous(),
        result,
        s_q,
        s_k,
        q_i8.stride(0),
        q_i8.stride(1),
        k_i8.stride(0),
        k_i8.stride(1),
        v_i8.stride(0),
        v_i8.stride(1),
        result.stride(0),
        result.stride(1),
        n_qblk,
        n_kblk,
        REPEAT=repeat,
        SM_SCALE_LOG2=(dim ** -0.5) * _LOG2E,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        D=dim,
        num_warps=8,
        num_stages=3,
    )
    return result
