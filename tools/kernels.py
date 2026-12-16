"""このサイトで使う Triton のカーネル。どれも短く、1 本が GPU の 1 つの部品を照らすように選んだ。
コンパイルの各段（dump.py）と RTX 5070 での計測（bench.py）の両方がここから読む。"""
import triton
import triton.language as tl


# ── 1. ベクトルの足し算：メモリの帯域と、まとめ読み（coalescing） ──
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


# 読むだけ：program ごとに足して 1 つ書く。STRIDE で隣どうしのスレッドの番地を離す
@triton.jit
def read_stride(x_ptr, out_ptr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64) * STRIDE
    x = tl.load(x_ptr + offs)
    tl.store(out_ptr + pid, tl.sum(x, axis=0))


# 読むだけ・何周もする（持続型）。program 数と BLOCK で「同時に読みに行っている量」を決める
@triton.jit
def read_persist(x_ptr, out_ptr, n_chunks, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c in range(pid, n_chunks, nprog):
        offs = c.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + offs)
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


# ── 2. ポインタ追い：1 回の読み出しの待ち時間（L1・L2・DRAM） ──
@triton.jit
def chase_kernel(p_ptr, out_ptr, steps, start):
    i = start
    for _ in range(steps):
        i = tl.load(p_ptr + i)
    tl.store(out_ptr, i)


@triton.jit
def chase_cg_kernel(p_ptr, out_ptr, steps, start):
    # .cg：L1 に置かず、毎回 L2 まで取りに行く（番地の変換もそのたびに要る）
    i = start
    for _ in range(steps):
        i = tl.load(p_ptr + i, cache_modifier='.cg')
    tl.store(out_ptr, i)


# ── 3. 行ごとの softmax：集める計算（warp の中のやりとり・共有メモリ）と融合 ──
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_stride + cols, mask=mask, other=-float('inf'))
    z = x - tl.max(x, axis=0)
    num = tl.exp(z)
    out = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_stride + cols, out, mask=mask)


# ── 4. 行列の積：Tensor Core・共有メモリのタイル・cp.async の段 ──
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
                  ACC16: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    group = GROUP_M * num_n
    gid = pid // group
    first_m = gid * GROUP_M
    gsize = min(num_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % group) % gsize)
    pid_n = (pid % group) // gsize
    rm = (pid_m * BM + tl.arange(0, BM)) % M
    rn = (pid_n * BN + tl.arange(0, BN)) % N
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    if ACC16:
        acc = tl.zeros((BM, BN), dtype=tl.float16)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=rk[None, :] < K - k * BK, other=0.0)
        b = tl.load(b_ptrs, mask=rk[:, None] < K - k * BK, other=0.0)
        if ACC16:
            acc = tl.dot(a, b, acc, out_dtype=tl.float16)
        else:
            acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_ak
        b_ptrs += BK * stride_bk
    c = acc.to(c_ptr.dtype.element_ty)
    cm = pid_m * BM + tl.arange(0, BM)
    cn = pid_n * BN + tl.arange(0, BN)
    tl.store(c_ptr + cm[:, None] * stride_cm + cn[None, :] * stride_cn, c, mask=(cm[:, None] < M) & (cn[None, :] < N))


# ── 5. 注意（FlashAttention の前向き）：オンライン softmax で N×N を作らない ──
@triton.jit
def attn_kernel(Q, K, V, O, sm_scale, stride_h, stride_n, N_CTX,
                D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64) * stride_h
    offs_m = start_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + off_h + offs_m[:, None] * stride_n + offs_d[None, :])
    m_i = tl.full([BM], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504  # log2(e)：exp を exp2 にする
    for start_n in range(0, N_CTX, BN):
        kt = tl.load(K + off_h + (start_n + offs_n)[None, :] * stride_n + offs_d[:, None])
        s = tl.dot(q, kt) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + off_h + (start_n + offs_n)[:, None] * stride_n + offs_d[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + off_h + offs_m[:, None] * stride_n + offs_d[None, :], acc.to(O.dtype.element_ty))
