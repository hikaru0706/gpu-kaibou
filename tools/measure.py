"""RTX 5070 での計測。段ごとに data/bench/<段>.json に書き、済んだ段は飛ばす（途中で止めても続きから）。
python -I tools/measure.py [段 …]   （GPU は tools/run_gpu.sh から。研究の実験が始まったら止められる）"""
import ctypes, json, math, os, pathlib, random, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
OUT = ROOT / 'data/bench'
OUT.mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.testing import do_bench  # noqa: E402
import kernels as K  # noqa: E402

DEV = 'cuda'
NSM = torch.cuda.get_device_properties(0).multi_processor_count


def smi():
    q = 'clocks.sm,clocks.mem,temperature.gpu,power.draw'
    r = subprocess.run(['nvidia-smi', f'--query-gpu={q}', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    v = [x.strip() for x in r.stdout.strip().split(',')]
    return dict(zip(['sm_mhz', 'mem_mhz', 'temp_c', 'power_w'], v))


def bench(fn, rep=100):
    return do_bench(fn, warmup=25, rep=rep, return_mode='median')  # ms、毎回 L2 を空にしてから


def loop_time(fn, iters):
    """L2 を空にせず続けて回す（L2 に載る大きさの実験用）。1 回あたりの ms"""
    fn(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = math.inf
    for _ in range(5):
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / iters)
    return best


# ── 段 ──
def step_chase():
    """ポインタ追い：128 B おきの節を乱順の輪でつなぎ、1 歩の時間を測る"""
    rows = []
    out = torch.empty(1, dtype=torch.int32, device=DEV)
    sizes = [4, 8, 16, 24, 32, 48, 64, 80, 96, 112, 128, 192, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576,
             32768, 40960, 49152, 65536, 98304, 131072, 262144]  # KiB
    for kib in sizes:
        nodes = kib * 1024 // 128
        g = torch.Generator().manual_seed(kib)
        order = torch.randperm(nodes, generator=g)
        nxt = torch.zeros(kib * 1024 // 4, dtype=torch.int32)
        nxt[order * 32] = (torch.roll(order, -1) * 32).to(torch.int32)  # 乱順の輪：order[i] → order[i+1]
        order = order.tolist()
        p = nxt.to(DEV)
        steps = max(20000, nodes)
        K.chase_kernel[(1,)](p, out, steps, order[0] * 32, num_warps=1)  # 温める
        torch.cuda.synchronize()
        st = smi()
        ms = loop_time(lambda: K.chase_kernel[(1,)](p, out, steps, order[0] * 32, num_warps=1), 1)
        ns = ms * 1e6 / steps
        rows.append({'kib': kib, 'steps': steps, 'ns': round(ns, 2), 'cycles_at_smclk': round(ns * float(st['sm_mhz']) / 1000, 1), **st})
        print('chase', kib, 'KiB', round(ns, 1), 'ns', rows[-1]['cycles_at_smclk'], 'cyc', flush=True)
        del p
    return rows


def step_stride():
    """隣のスレッドの番地を STRIDE 要素（4 B ずつ）離して読む。役に立つ読み出しの帯域"""
    rows = []
    n_use = 1 << 23  # 使う要素 8M 個 = 32 MiB
    BLOCK = 1024
    for s in (1, 2, 4, 8, 16, 32, 64):
        x = torch.ones(n_use * s, dtype=torch.float32, device=DEV)
        out = torch.empty(n_use // BLOCK, dtype=torch.float32, device=DEV)
        f = lambda: K.read_stride[(n_use // BLOCK,)](x, out, STRIDE=s, BLOCK=BLOCK, num_warps=4)
        ms = bench(f)
        rows.append({'stride': s, 'ms': ms, 'useful_gbs': n_use * 4 / ms / 1e6})
        print('stride', s, round(rows[-1]['useful_gbs'], 1), 'GB/s', flush=True)
        del x
    return rows


def step_size():
    """読むだけのカーネルを、L2 を空にせず続けて回す。大きさを変えて帯域を測る（L2 の 48 MB の崖）"""
    rows = []
    BLOCK = 4096
    for kib in (64, 256, 1024, 4096, 8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 98304, 131072, 262144, 524288, 1048576):
        n = kib * 1024 // 4
        x = torch.ones(n, dtype=torch.float32, device=DEV)
        out = torch.empty(n // BLOCK, dtype=torch.float32, device=DEV)
        f = lambda: K.read_stride[(n // BLOCK,)](x, out, STRIDE=1, BLOCK=BLOCK, num_warps=8)
        iters = max(3, min(2000, int(2e9 / (kib * 1024))))
        ms = loop_time(f, iters)
        rows.append({'kib': kib, 'ms': ms, 'gbs': kib * 1024 / ms / 1e6})
        print('size', kib, round(rows[-1]['gbs'], 1), 'GB/s', flush=True)
        del x
    return rows


def step_inflight():
    """持続型の読み出し：program 数 × BLOCK で同時に読みに行く量を変え、帯域の伸びを見る（リトルの法則）"""
    rows = []
    n = 1 << 27  # 512 MiB
    x = torch.ones(n, dtype=torch.float32, device=DEV)
    for per_sm in (1, 2, 3, 4, 6, 8, 12):
        for BLOCK in (128, 256, 512, 1024, 2048, 4096, 8192):
            grid = NSM * per_sm
            out = torch.empty(grid, dtype=torch.float32, device=DEV)
            f = lambda: K.read_persist[(grid,)](x, out, n // BLOCK, BLOCK=BLOCK, num_warps=4)
            ms = bench(f, rep=60)
            rows.append({'per_sm': per_sm, 'block': BLOCK, 'inflight_kib_per_sm': per_sm * BLOCK * 4 / 1024,
                         'ms': ms, 'gbs': n * 4 / ms / 1e6})
            print('inflight', per_sm, BLOCK, round(rows[-1]['gbs'], 1), flush=True)
    return rows


def step_add():
    rows = []
    for n in (1 << 20, 1 << 24, 1 << 26, 1 << 28):
        x = torch.rand(n, device=DEV); y = torch.rand(n, device=DEV); o = torch.empty_like(x)
        for BLOCK, W in ((256, 2), (1024, 4), (4096, 8)):
            f = lambda: K.add_kernel[(triton.cdiv(n, BLOCK),)](x, y, o, n, BLOCK=BLOCK, num_warps=W)
            f(); assert torch.equal(o, x + y)
            ms = bench(f)
            rows.append({'n': n, 'impl': f'triton B{BLOCK} w{W}', 'ms': ms, 'gbs': 3 * n * 4 / ms / 1e6})
        ms = bench(lambda: torch.add(x, y, out=o))
        rows.append({'n': n, 'impl': 'torch', 'ms': ms, 'gbs': 3 * n * 4 / ms / 1e6})
        print('add', n, [round(r['gbs']) for r in rows[-4:]], flush=True)
        del x, y, o
    return rows


def naive_softmax(x):
    m = x.max(dim=1)[0]
    z = x - m[:, None]
    num = torch.exp(z)
    den = num.sum(dim=1)
    return num / den[:, None]


def step_softmax():
    rows = []
    M = 4096
    for N in (128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        x = torch.randn(M, N, device=DEV)
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        W = 4 if BLOCK <= 2048 else (8 if BLOCK <= 8192 else 16)
        f = lambda: K.softmax_kernel[(M,)](y, x, x.stride(0), y.stride(0), N, BLOCK=BLOCK, num_warps=W)
        f(); assert torch.allclose(y, torch.softmax(x, 1), atol=1e-6)
        r = {'N': N, 'bytes': 2 * M * N * 4}
        for name, fn in (('triton', f), ('torch', lambda: torch.softmax(x, 1)), ('naive', lambda: naive_softmax(x))):
            ms = bench(fn)
            r[name + '_ms'] = ms
            r[name + '_gbs'] = 2 * M * N * 4 / ms / 1e6
        rows.append(r)
        print('softmax', N, round(r['triton_gbs']), round(r['torch_gbs']), round(r['naive_gbs']), flush=True)
    return rows


def mm(a, b, BM, BN, BK, W, S, acc16=False, out=None):
    M, Kd = a.shape; N = b.shape[1]
    c = out if out is not None else torch.empty(M, N, device=DEV, dtype=torch.float16 if a.dtype == torch.float8_e4m3fn else a.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    k = K.matmul_kernel[grid](a, b, c, M, N, Kd, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                              BM=BM, BN=BN, BK=BK, GROUP_M=8, ACC16=acc16, num_warps=W, num_stages=S)
    return c, k


CFGS = [(BM, BN, BK, W, S) for BM in (64, 128, 256) for BN in (64, 128, 256) for BK in (32, 64) for W in (4, 8) for S in (2, 3, 4, 5)
        if max(1, S - 1) * (BM + BN) * BK * 2 <= 101376 and BM * BN <= 128 * 256 and not (W == 4 and BM * BN >= 256 * 128)]


def fits(cfg, e=2):
    BM, BN, BK, W, S = cfg
    return max(1, S - 1) * (BM + BN) * BK * e <= 101376


def step_mm_cfg():
    """4096³ bf16 で、タイル・warp・段数を変えて TFLOPS・共有メモリ・レジスタ・同時に載るブロック数"""
    cu = ctypes.CDLL('libcuda.so.1')
    rows = []
    n = 4096
    a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16); b = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
    ref = (a.float() @ b.float())
    for cfg in CFGS:
        BM, BN, BK, W, S = cfg
        try:
            c, k = mm(a, b, *cfg)
        except Exception as ex:  # noqa: BLE001
            rows.append({'cfg': cfg, 'error': type(ex).__name__}); continue
        err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
        ms = bench(lambda: mm(a, b, *cfg, out=c), rep=60)
        nb = ctypes.c_int()
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), ctypes.c_void_p(k.function), W * 32, ctypes.c_size_t(k.metadata.shared))
        rows.append({'cfg': cfg, 'ms': ms, 'tflops': 2 * n ** 3 / ms / 1e9, 'smem': k.metadata.shared, 'regs': k.n_regs,
                     'spills': k.n_spills, 'blocks_per_sm': nb.value, 'relerr': err})
        print('mm_cfg', cfg, round(rows[-1]['tflops'], 1), k.metadata.shared, k.n_regs, nb.value, flush=True)
    rows.append({'torch_ms': bench(lambda: a @ b), 'n': n})
    rows[-1]['torch_tflops'] = 2 * n ** 3 / rows[-1]['torch_ms'] / 1e9
    print('torch', rows[-1]['torch_tflops'], flush=True)
    return rows


def step_mm_sq():
    """正方行列の大きさを変えて：Triton（少しの設定から最速）と torch（cuBLAS）。bf16→fp32 足し込み・fp16→fp16 足し込み・fp8"""
    rows = []
    pick = [(128, 128, 64, 8, 4), (128, 128, 64, 4, 3), (128, 256, 64, 8, 3), (64, 128, 64, 4, 4), (128, 128, 32, 4, 4), (64, 64, 64, 4, 4)]
    for n in (256, 512, 1024, 2048, 4096, 6144, 8192):
        a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16); b = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
        a16, b16 = a.half(), b.half()
        r = {'n': n}
        r['torch_bf16_tflops'] = 2 * n ** 3 / bench(lambda: a @ b) / 1e9
        r['torch_fp16_tflops'] = 2 * n ** 3 / bench(lambda: a16 @ b16) / 1e9
        for tag, (x, y, acc16) in {'tri_bf16': (a, b, False), 'tri_fp16acc32': (a16, b16, False), 'tri_fp16acc16': (a16, b16, True)}.items():
            best = 0
            for cfg in pick:
                c, _ = mm(x, y, *cfg, acc16=acc16)
                best = max(best, 2 * n ** 3 / bench(lambda: mm(x, y, *cfg, acc16=acc16, out=c), rep=50) / 1e9)
            r[tag + '_tflops'] = best
        try:
            a8 = a.to(torch.float8_e4m3fn); b8 = b.to(torch.float8_e4m3fn)
            best = 0
            for cfg in [(128, 128, 128, 8, 3), (128, 128, 64, 8, 4), (128, 256, 128, 8, 2), (64, 128, 128, 4, 4)]:
                if not fits(cfg, 1):
                    continue
                c, _ = mm(a8, b8, *cfg)
                best = max(best, 2 * n ** 3 / bench(lambda: mm(a8, b8, *cfg, out=c), rep=50) / 1e9)
            r['tri_fp8_tflops'] = best
        except Exception as ex:  # noqa: BLE001
            r['tri_fp8_error'] = f'{type(ex).__name__}: {ex}'[:200]
        r.update(smi())
        rows.append(r)
        print('mm_sq', n, {k: round(v, 1) for k, v in r.items() if k.endswith('tflops')}, flush=True)
        del a, b, a16, b16
    return rows


def step_stages():
    rows = []
    n = 4096
    a = torch.randn(n, n, device=DEV, dtype=torch.bfloat16); b = torch.randn(n, n, device=DEV, dtype=torch.bfloat16)
    for BM, BN, BK, W in ((128, 128, 64, 8), (128, 128, 32, 4), (64, 128, 64, 4)):
        for S in (1, 2, 3, 4, 5, 6):
            if not fits((BM, BN, BK, W, S)):
                continue
            c, k = mm(a, b, BM, BN, BK, W, S)
            ms = bench(lambda: mm(a, b, BM, BN, BK, W, S, out=c), rep=60)
            rows.append({'cfg': [BM, BN, BK, W], 'stages': S, 'smem': k.metadata.shared, 'tflops': 2 * n ** 3 / ms / 1e9})
            print('stages', BM, BN, BK, W, S, k.metadata.shared, round(rows[-1]['tflops'], 1), flush=True)
    return rows


def step_waves():
    """1 SM に 1 ブロックしか載らない設定（共有メモリ 98,304 B）で、タイルの数を 8 ずつ増やす"""
    rows = []
    M, Kd = 1024, 4096
    a = torch.randn(M, Kd, device=DEV, dtype=torch.bfloat16)
    for j in range(1, 31):
        N = 128 * j
        b = torch.randn(Kd, N, device=DEV, dtype=torch.bfloat16)
        c, k = mm(a, b, 128, 128, 64, 8, 4)
        ms = bench(lambda: mm(a, b, 128, 128, 64, 8, 4, out=c), rep=60)
        rows.append({'tiles': 8 * j, 'N': N, 'ms': ms, 'smem': k.metadata.shared, 'tflops': 2 * M * N * Kd / ms / 1e9})
        print('waves', 8 * j, round(ms, 4), flush=True)
    return rows


def step_attn():
    rows = []
    H, D = 16, 64
    for N in (512, 1024, 2048, 4096, 8192, 16384):
        q, k_, v = (torch.randn(H, N, D, device=DEV, dtype=torch.float16) for _ in range(3))
        o = torch.empty_like(q)
        scale = D ** -0.5
        best = (0, None)
        for BM, BN, W, S in ((128, 64, 4, 3), (128, 64, 8, 3), (64, 64, 4, 3), (128, 32, 4, 3), (128, 128, 8, 2)):
            f = lambda: K.attn_kernel[(N // BM, H)](q, k_, v, o, scale, q.stride(0), q.stride(1), N, D=D, BM=BM, BN=BN, num_warps=W, num_stages=S)
            f()
            ms = bench(f, rep=50)
            if best[1] is None or ms < best[1]:
                best = ((BM, BN, W, S), ms)
        flops = 4 * H * N * N * D
        r = {'N': N, 'triton_cfg': best[0], 'triton_ms': best[1], 'triton_tflops': flops / best[1] / 1e9}
        ref = torch.nn.functional.scaled_dot_product_attention(q[None], k_[None], v[None])[0]
        BM, BN, W, S = best[0]
        K.attn_kernel[(N // BM, H)](q, k_, v, o, scale, q.stride(0), q.stride(1), N, D=D, BM=BM, BN=BN, num_warps=W, num_stages=S)
        r['maxerr'] = (o.float() - ref.float()).abs().max().item()
        ms = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q[None], k_[None], v[None]), rep=50)
        r['sdpa_ms'] = ms; r['sdpa_tflops'] = flops / ms / 1e9
        if N <= 8192:
            def naive():
                s = (q @ k_.transpose(1, 2)) * scale
                return torch.softmax(s, -1) @ v
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                naive(); torch.cuda.synchronize()
                r['naive_extra_mib'] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                ms = bench(naive, rep=30)
                r['naive_ms'] = ms; r['naive_tflops'] = flops / ms / 1e9
            except torch.OutOfMemoryError:
                r['naive_oom'] = True
                torch.cuda.empty_cache()
        rows.append(r)
        print('attn', N, round(r['triton_tflops'], 1), round(r['sdpa_tflops'], 1), round(r.get('naive_tflops', 0), 1), flush=True)
        del q, k_, v, o
    return rows


def step_occ():
    """占有率の計算機の答え合わせ：レジスタ・共有メモリ・warp 数から出す数と、ドライバの数"""
    cu = ctypes.CDLL('libcuda.so.1')
    rows = []
    x = torch.rand(1 << 20, device=DEV); o = torch.empty_like(x)
    cases = []
    for BLOCK, W in ((256, 1), (256, 2), (1024, 4), (4096, 8), (8192, 16), (16384, 32)):
        k = K.add_kernel[(4,)](x, x, o, x.numel(), BLOCK=BLOCK, num_warps=W)
        cases.append((f'add B{BLOCK} w{W}', k, W))
    a = torch.randn(512, 512, device=DEV, dtype=torch.bfloat16)
    for cfg in ((64, 64, 32, 4, 2), (64, 64, 64, 4, 3), (128, 64, 64, 4, 3), (128, 128, 64, 8, 3), (128, 128, 64, 8, 4), (128, 256, 64, 8, 3), (256, 128, 32, 8, 3)):
        _, k = mm(a, a, *cfg)
        cases.append((f'matmul {cfg}', k, cfg[3]))
    for name, k, W in cases:
        nb = ctypes.c_int()
        cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(nb), ctypes.c_void_p(k.function), W * 32, ctypes.c_size_t(k.metadata.shared))
        rows.append({'name': name, 'warps': W, 'regs': k.n_regs, 'smem': k.metadata.shared, 'driver_blocks': nb.value})
        print('occ', rows[-1], flush=True)
    return rows


def step_tlb():
    """L1 を通らない（.cg）ポインタ追いを 2 通りで：
    dense＝128 B おき（L2 の容量と番地の変換の両方が効く）、sparse＝2 MiB ごとに 1 つだけ（キャッシュには少ししか載らないので、効くのは番地の変換だけ）"""
    rows = []
    out = torch.empty(1, dtype=torch.int32, device=DEV)
    PAGE = 2 << 20
    def run(kind, mib, idx):  # idx: 節の番地（int32 の要素の番号）の一覧
        n = len(idx)
        g = torch.Generator().manual_seed(mib * 7 + (kind == 'sparse'))
        order = idx[torch.randperm(n, generator=g)]
        nxt = torch.zeros(mib << 18, dtype=torch.int32)
        nxt[order] = torch.roll(order, -1).to(torch.int32)
        p = nxt.to(DEV)
        steps = max(20000, n)
        K.chase_cg_kernel[(1,)](p, out, steps, int(order[0]), num_warps=1)
        torch.cuda.synchronize()
        st = smi()
        ms = loop_time(lambda: K.chase_cg_kernel[(1,)](p, out, steps, int(order[0]), num_warps=1), 1)
        ns = ms * 1e6 / steps
        rows.append({'kind': kind, 'mib': mib, 'nodes': n, 'ns': round(ns, 2), **st})
        print('tlb', kind, mib, 'MiB', n, round(ns, 1), 'ns', flush=True)
        del p, nxt
    for mib in (1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 128, 256):
        run('dense', mib, torch.arange(mib << 13, dtype=torch.int64) * 32)
    for mib in (4, 8, 16, 24, 32, 40, 48, 64, 96, 128, 256, 512, 1024):
        k = torch.arange(mib // 2, dtype=torch.int64)
        run('sparse', mib, (k * PAGE + (k * 33 * 128) % PAGE) // 4)  # 同じ L2 の組に集まらないよう、ページの中の位置を少しずつずらす
    return rows


STEPS = {'tlb': step_tlb, 'occ': step_occ, 'chase': step_chase, 'stride': step_stride, 'size': step_size, 'inflight': step_inflight, 'add': step_add,
         'softmax': step_softmax, 'mm_cfg': step_mm_cfg, 'mm_sq': step_mm_sq, 'stages': step_stages, 'waves': step_waves, 'attn': step_attn}


def main():
    want = sys.argv[1:] or list(STEPS)
    for name in want:
        f = OUT / f'{name}.json'
        if f.exists():
            print('skip', name); continue
        t0 = time.time(); st = smi()
        try:
            rows = STEPS[name]()
        except Exception as ex:  # noqa: BLE001  失敗した段は記録して飛ばす（直してから json を消して測り直す）
            import traceback; traceback.print_exc()
            rows = [{'error': f'{type(ex).__name__}: {ex}'[:500]}]
        meta = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'triton': triton.__version__,
                'start': st, 'end': smi(), 'sec': round(time.time() - t0, 1), 'when': time.strftime('%Y-%m-%d %H:%M')}
        f.write_text(json.dumps({'meta': meta, 'rows': rows}, ensure_ascii=False, indent=1))
        print('done', name, meta['sec'], 's', flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
