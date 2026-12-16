"""data/bench/*.json（measure.py）と data/ir/summary.json（dump.py）から、
本文に差しこむ値（data/facts.json）と図（data/charts.json）を作る。数字はすべてここで計算する。"""
import json, math, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
B = ROOT / 'data/bench'
IR = json.loads((ROOT / 'data/ir/summary.json').read_text())
F, C = {}, {}


def load(name):
    p = B / f'{name}.json'
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if d['rows'] and 'error' in d['rows'][0]:
        print('error in', name, d['rows'][0]['error'][:200])
        return None
    return d


def load_runs(name):
    """name.json と name_run*.json（測り直した回）をまとめ、TFLOPS を中央値にする"""
    import statistics
    files = sorted(B.glob(f'{name}_run*.json')) + [B / f'{name}.json']
    runs = [json.loads(f.read_text()) for f in files if f.exists()]
    if not runs:
        return None
    base = runs[-1]
    key = (lambda r: (tuple(r['cfg']), r.get('stages'))) if 'cfg' in base['rows'][0] else None
    for r in base['rows']:
        if 'cfg' in r:
            vals = [x['tflops'] for run in runs for x in run['rows'] if 'cfg' in x and key(x) == key(r)]
            r['tflops_runs'] = vals
            r['tflops'] = statistics.median(vals)
        elif 'torch_tflops' in r:
            vals = [x['torch_tflops'] for run in runs for x in run['rows'] if 'torch_tflops' in x]
            r['torch_runs'] = vals
            r['torch_tflops'] = statistics.median(vals)
    base['n_runs'] = len(runs)
    return base


def n(v, d=0):
    return f'{v:,.{d}f}'


def table(cols, rows, cap=None, num=None):
    num = num or [i > 0 for i in range(len(cols))]
    h = '<div class="tablewrap"><table>' + (f'<caption>{cap}</caption>' if cap else '')
    h += '<thead><tr>' + ''.join(f'<th{" class=num" if num[i] else ""}>{c}</th>' for i, c in enumerate(cols)) + '</tr></thead>'
    for r in rows:
        cls = ' class="me"' if r and isinstance(r[-1], dict) else ''
        r = [x for x in r if not isinstance(x, dict)]
        h += f'<tr{cls}>' + ''.join(f'<td{" class=num" if num[i] else ""}>{x}</td>' for i, x in enumerate(r)) + '</tr>'
    return h + '</table></div>'


def occ_formula(w, r, s):
    rw = math.ceil(r * 32 / 256) * 256
    lim = [24, 48 // w, (16384 // rw) * 4 // w, 102400 // (math.ceil((s + 1024) / 128) * 128)]
    return min(lim)


metas = []

# ── 占有率 ──
d = load('occ')
presets = []
if d:
    metas.append(d['meta'])
    rows = []
    for r in d['rows']:
        f = occ_formula(r['warps'], r['regs'], r['smem'])
        ok = '一致' if f == r['driver_blocks'] else f'違う'
        rows.append([r['name'], r['warps'], r['regs'], n(r['smem']), f, r['driver_blocks'], ok])
        presets.append({'name': r['name'].replace('matmul ', 'matmul ').replace(' ', ' '), 'w': r['warps'], 'r': r['regs'], 's': r['smem']})
    F['occ_match'] = sum(1 for x in rows if x[-1] == '一致')
    F['occ_n'] = len(rows)
    F['occ_table'] = table(['カーネル（設定）', 'warp', 'レジスタ', '共有メモリ B', '式', 'ドライバ', ''], rows,
                           cap='1 SM に載るブロックの数：上の式と、ドライバ（cuOccupancyMaxActiveBlocksPerMultiprocessor）の答え',
                           num=[False, True, True, True, True, True, False])
for name, key in (('softmax（N=1,024）', 'softmax'), ('attention（128/64、d=64）', 'attn')):
    s = IR[key]
    presets.append({'name': name, 'w': s['num_warps'], 'r': s['regs'], 's': s['shared']})
F['occ_presets'] = json.dumps(presets, ensure_ascii=False)

# ── ポインタ追い ──
d = load('chase')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['chase'] = {'title': '1 歩の待ち時間（ポインタ追い、128 B おきの乱順の輪）', 'sub': '横軸は輪の大きさ（対数）。L1・L2・DRAM の 3 段が出るか',
                  'x': {'label': '輪の大きさ', 'log': True, 'fmt': 'kib', 'ticks': [4, 32, 256, 2048, 16384, 131072]},
                  'y': {'label': 'ns / 歩', 'fmt': None, 'ticks': [0, 200, 400, 600, 800], 'unit': 'ns'},
                  'vrefs': [{'x': 128, 'label': '128 KiB'}, {'x': 49152, 'label': 'L2 48 MiB'}],
                  'series': [{'name': '128 B おきの輪（ふつうの読み出し）', 'slot': 1, 'pts': [[r['kib'], r['ns']] for r in rows]}],
                  'endlabels': False,
                  'table': {'cols': ['輪の大きさ', 'ns / 歩', 'クロック / 歩', 'SM クロック MHz'],
                            'rows': [[f"{r['kib']:,} KiB", f"{r['ns']:.1f}", f"{r['cycles_at_smclk']:.0f}", r['sm_mhz']] for r in rows]}}
    t = load('tlb')
    if t:
        sp = [r for r in t['rows'] if r['kind'] == 'sparse']
        C['chase']['series'].append({'name': '2 MiB に 1 つだけ（L1 を通らない .cg）', 'slot': 2, 'pts': [[r['mib'] * 1024, r['ns']] for r in sp]})
        C['chase']['x']['ticks'] = [4, 32, 256, 2048, 16384, 131072, 1048576]
        C['chase']['table']['cols'].append('2 MiB に 1 つ ns')
        spm = {r['mib'] * 1024: r['ns'] for r in sp}
        for row in C['chase']['table']['rows']:
            k = int(row[0].replace(',', '').split()[0])
            row.append(f"{spm[k]:.1f}" if k in spm else '—')
        F['tlb_sparse_range'] = f"{min(r['ns'] for r in sp):.0f}〜{max(r['ns'] for r in sp):.0f}"
        F['tlb_dense'] = {r['mib']: r['ns'] for r in t['rows'] if r['kind'] == 'dense'}
    by = {r['kib']: r for r in rows}
    F['chase_l1_ns'] = f"{by[16]['ns']:.0f}"
    F['chase_l1_cyc'] = f"{by[16]['cycles_at_smclk']:.0f}"
    F['chase_l2_ns'] = f"{by[4096]['ns']:.0f}"
    F['chase_l2_cyc'] = f"{by[4096]['cycles_at_smclk']:.0f}"
    big = [r['ns'] for r in rows if r['kib'] >= 98304]
    F['dram_ns'] = f"{min(big):.0f}"
    F['dram_ns_max'] = f"{max(big):.0f}"

# ── 番地を離す ──
d = load('stride')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    peak = rows[0]['useful_gbs']
    C['stride'] = {'title': '番地を離したときの「役に立つ」読み出しの帯域', 'sub': '隣のスレッドとの間隔（4 バイトの要素いくつ分か）を変える。破線は予想（s=1 の値 × max(1/s, 1/8)）',
                   'x': {'label': 'STRIDE（要素）', 'log': True, 'fmt': 'pow2', 'ticks': [1, 2, 4, 8, 16, 32, 64]},
                   'y': {'label': 'GB/s', 'ticks': [0, 100, 200, 300, 400, 500, 600, 700], 'max': 720, 'unit': 'GB/s'},
                   'refs': [{'y': 672, 'label': '仕様 672'}],
                   'series': [{'name': '測った値', 'slot': 1, 'pts': [[r['stride'], r['useful_gbs']] for r in rows]},
                              {'name': '予想', 'slot': 2, 'dash': True, 'pts': [[r['stride'], peak * max(1 / r['stride'], 1 / 8)] for r in rows]}],
                   'table': {'cols': ['STRIDE', '役に立つ GB/s', '予想 GB/s', '時間 ms'],
                             'rows': [[r['stride'], f"{r['useful_gbs']:.0f}", f"{peak * max(1 / r['stride'], 1 / 8):.0f}", f"{r['ms']:.3f}"] for r in rows]}}
    F['stride_rows'] = {r['stride']: r['useful_gbs'] for r in rows}

# ── 大きさ（L2 の崖） ──
d = load('size')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['size'] = {'title': '読むだけのカーネルを L2 を空にせず回したときの帯域', 'sub': '横軸は読む量（対数）。48 MiB の前後で何が起きるか',
                 'x': {'label': '読む量', 'log': True, 'fmt': 'kib', 'ticks': [64, 1024, 16384, 49152, 262144, 1048576]},
                 'y': {'label': 'GB/s', 'ticks': [0, 500, 1000, 1500, 2000, 2500], 'unit': 'GB/s'},
                 'refs': [{'y': 672, 'label': 'DRAM 672'}],
                 'vrefs': [{'x': 49152, 'label': 'L2 48 MiB'}],
                 'series': [{'name': '測った値', 'slot': 1, 'pts': [[r['kib'], r['gbs']] for r in rows]}], 'endlabels': False,
                 'table': {'cols': ['読む量', 'GB/s', '1 回 ms'], 'rows': [[f"{r['kib']:,} KiB", f"{r['gbs']:.0f}", f"{r['ms']:.4f}"] for r in rows]}}
    l2 = [r['gbs'] for r in rows if 4096 <= r['kib'] <= 40960]
    F['l2_gbs'] = n(max(l2))
    dram = [r['gbs'] for r in rows if r['kib'] >= 262144]
    F['size_dram_gbs'] = n(max(dram))

# ── 同時に読む量 ──
d = load('inflight')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    lat = float(F.get('dram_ns', 600))
    xs = sorted(set(r['inflight_kib_per_sm'] for r in rows))
    best = {}
    for r in rows:
        k = r['inflight_kib_per_sm']
        best[k] = max(best.get(k, 0), r['gbs'])
    model = [[x, min(672, 48 * x * 1024 / lat)] for x in xs]  # KiB × 48 / ns → GB/s
    C['inflight'] = {'title': 'SM あたり同時に読みに行く量と帯域', 'sub': f'点は program 数 × BLOCK の組み合わせ 49 通り。破線はリトルの法則（待ち時間 {lat:.0f} ns で一定とした予想）',
                     'kind': 'scatter',
                     'x': {'label': 'SM あたり同時に読む量（KiB）', 'log': True, 'fmt': None, 'ticks': [0.5, 2, 8, 32, 128]},
                     'y': {'label': 'GB/s', 'ticks': [0, 100, 200, 300, 400, 500, 600, 700], 'max': 720, 'unit': 'GB/s'},
                     'refs': [{'y': 672, 'label': '仕様 672'}],
                     'series': [{'name': '測った値', 'slot': 1, 'pts': [[r['inflight_kib_per_sm'], r['gbs'], f"{r['per_sm']} program/SM × BLOCK {r['block']}"] for r in rows]},
                                {'name': 'リトルの法則の予想', 'slot': 2, 'pts': model}],
                     'table': {'cols': ['program / SM', 'BLOCK', 'KiB / SM', 'GB/s'],
                               'rows': [[r['per_sm'], r['block'], f"{r['inflight_kib_per_sm']:g}", f"{r['gbs']:.0f}"] for r in rows]}}
    F['little_kib'] = n(672e9 * lat * 1e-9 / 1024)
    F['little_per_sm'] = f"{672e9 * lat * 1e-9 / 1024 / 48:.1f}"
    F['inflight_best'] = n(max(r['gbs'] for r in rows))

# ── 足し算 ──
d = load('add')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    F['add_table'] = table(['要素の数', '実装', '時間 ms', 'GB/s（12 B/要素）', '672 に対して'],
                           [[n(r['n']), r['impl'], f"{r['ms']:.3f}", n(r['gbs']), f"{r['gbs'] / 672 * 100:.0f}%"] for r in rows],
                           num=[True, False, True, True, True])
    big = [r for r in rows if r['n'] == 1 << 28]
    F['add_best'] = n(max(r['gbs'] for r in big))
    F['add_torch'] = n([r['gbs'] for r in big if r['impl'] == 'torch'][0])

# ── softmax ──
d = load('softmax')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['softmax'] = {'title': 'softmax の役に立つ帯域（4,096 行 × N 列、fp32）', 'sub': '2 × 4,096 × N × 4 バイトを時間で割った値。横軸は行の長さ N',
                    'x': {'label': '行の長さ N', 'log': True, 'fmt': 'pow2', 'ticks': [128, 512, 2048, 8192]},
                    'y': {'label': 'GB/s', 'ticks': [0, 100, 200, 300, 400, 500, 600, 700], 'max': 720, 'unit': 'GB/s'},
                    'refs': [{'y': 672, 'label': '仕様 672'}],
                    'series': [{'name': 'Triton（融合）', 'slot': 1, 'pts': [[r['N'], r['triton_gbs']] for r in rows]},
                               {'name': 'torch.softmax', 'slot': 3, 'pts': [[r['N'], r['torch_gbs']] for r in rows]},
                               {'name': '素直な 5 カーネル', 'slot': 2, 'pts': [[r['N'], r['naive_gbs']] for r in rows]}],
                    'table': {'cols': ['N', 'Triton GB/s', 'torch GB/s', '素直 GB/s', '素直 ÷ Triton の時間'],
                              'rows': [[r['N'], f"{r['triton_gbs']:.0f}", f"{r['torch_gbs']:.0f}", f"{r['naive_gbs']:.0f}", f"{r['naive_ms'] / r['triton_ms']:.2f}"] for r in rows]}}
    F['softmax_rows'] = rows

# ── 行列積 ──
d = load_runs('mm_cfg')
if d:
    metas.append(d['meta'])
    rows = [r for r in d['rows'] if 'tflops' in r]
    torch_t = [r for r in d['rows'] if 'torch_tflops' in r][0]['torch_tflops']
    ser = {1: [], 2: [], 3: []}
    for r in rows:
        bm, bn, bk, w, s = r['cfg']
        ai = bm * bn / (bm + bn)
        ser[min(3, r['blocks_per_sm'])].append([r['smem'] / 1024, r['tflops'], f"{bm}×{bn}×{bk}・warp {w}・段 {s}（{r['regs']} レジスタ）"])
    C['mmcfg'] = {'title': '4096³ bf16：設定ごとの速さと共有メモリ', 'sub': f'{len(rows)} 通り、3 回測った中央値。色は 1 SM に同時に載るブロックの数（ドライバの値）。破線は torch（cuBLAS）',
                  'kind': 'scatter',
                  'x': {'label': '共有メモリ（KiB / ブロック）', 'ticks': [0, 24, 48, 72, 96], 'min': 0, 'max': 100},
                  'y': {'label': 'TFLOPS', 'ticks': [0, 20, 40, 60, 80], 'unit': 'TFLOPS'},
                  'refs': [{'y': torch_t, 'label': f'cuBLAS {torch_t:.0f}'}],
                  'series': [{'name': '1 ブロック / SM', 'slot': 1, 'pts': ser[1]}, {'name': '2 ブロック / SM', 'slot': 2, 'pts': ser[2]},
                             {'name': '3 以上', 'slot': 3, 'pts': ser[3]}]}
    import statistics
    F['mmcfg_by_blocks'] = {b: round(statistics.median([r['tflops'] for r in rows if min(3, r['blocks_per_sm']) == b]), 1) for b in (1, 2, 3)}
    F['mmcfg_count_by_blocks'] = {b: sum(1 for r in rows if min(3, r['blocks_per_sm']) == b) for b in (1, 2, 3)}
    F['mmcfg_runs'] = d.get('n_runs')
    for b in (1, 2, 3):
        F[f'mmcfg_by_blocks_{b}'] = f"{F['mmcfg_by_blocks'][b]:.1f}"
        F[f'mmcfg_count_by_blocks_{b}'] = F['mmcfg_count_by_blocks'][b]
    top = sorted(rows, key=lambda r: -r['tflops'])
    F['mmcfg_n'] = len(rows)
    F['mmcfg_torch'] = f'{torch_t:.1f}'
    F['mmcfg_top'] = top[:8]
    F['mmcfg_all'] = rows
    F['mmcfg_table'] = table(['設定 BM×BN×BK・warp・段', 'TFLOPS', '共有メモリ B', 'レジスタ', 'ブロック / SM', 'タイルの比 FLOP/B'],
                             [[f"{r['cfg'][0]}×{r['cfg'][1]}×{r['cfg'][2]}・{r['cfg'][3]}・{r['cfg'][4]}", f"{r['tflops']:.1f}", n(r['smem']), r['regs'],
                               r['blocks_per_sm'], f"{r['cfg'][0] * r['cfg'][1] / (r['cfg'][0] + r['cfg'][1]):.0f}"] for r in top[:8]] +
                             [[f"（遅いほうから 3 つ）{r['cfg'][0]}×{r['cfg'][1]}×{r['cfg'][2]}・{r['cfg'][3]}・{r['cfg'][4]}", f"{r['tflops']:.1f}", n(r['smem']), r['regs'],
                               r['blocks_per_sm'], f"{r['cfg'][0] * r['cfg'][1] / (r['cfg'][0] + r['cfg'][1]):.0f}"] for r in top[-3:]],
                             cap='速いほうから 8 つと、遅いほうから 3 つ', num=[False, True, True, True, True, True])

d = load_runs('stages')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r['cfg']), []).append(r)
    slots = [1, 2, 3]
    C['stages'] = {'title': '段数（num_stages）と速さ（4096³ bf16）', 'sub': '3 回測った中央値。共有メモリに入る段数だけ',
                   'x': {'label': '段数', 'ticks': [1, 2, 3, 4, 5, 6], 'min': 0.8, 'max': 6.2, 'fmt': 'int'},
                   'y': {'label': 'TFLOPS', 'ticks': [0, 20, 40, 60, 80], 'unit': 'TFLOPS'},
                   'series': [{'name': f'{k[0]}×{k[1]}×{k[2]}・warp {k[3]}', 'slot': slots[i], 'pts': [[r['stages'], r['tflops']] for r in g]}
                              for i, (k, g) in enumerate(groups.items())], 'endlabels': False,
                   'table': {'cols': ['設定', '段数', '共有メモリ B', 'TFLOPS'],
                             'rows': [[f"{r['cfg'][0]}×{r['cfg'][1]}×{r['cfg'][2]}・{r['cfg'][3]}", r['stages'], f"{r['smem']:,}", f"{r['tflops']:.1f}"] for r in rows]}}
    F['stages_rows'] = rows

d = load('waves')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['waves'] = {'title': 'タイルの数と時間（1 SM に 1 ブロック、M=1,024・K=4,096）', 'sub': '破線は 48 の倍数。予想では、その直後に段が上がる',
                  'x': {'label': 'タイル（ブロック）の数', 'ticks': [48, 96, 144, 192, 240], 'min': 0, 'max': 248, 'fmt': 'int'},
                  'y': {'label': 'ms', 'ticks': [0, 0.5, 1, 1.5, 2, 2.5], 'unit': 'ms'},
                  'vrefs': [{'x': 48 * k, 'label': ''} for k in range(1, 6)],
                  'series': [{'name': '測った値', 'slot': 1, 'pts': [[r['tiles'], r['ms']] for r in rows]}], 'endlabels': False,
                  'table': {'cols': ['タイル', 'N', 'ms', 'TFLOPS'], 'rows': [[r['tiles'], r['N'], f"{r['ms']:.4f}", f"{r['tflops']:.1f}"] for r in rows]}}
    F['waves_rows'] = rows

d = load('mm_sq')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['mmsq'] = {'title': '正方行列の積の速さ', 'sub': 'Triton は 6 つの設定から最速。bf16 は FP32 で足し込み',
                 'x': {'label': '行列の大きさ n', 'log': True, 'fmt': 'pow2', 'ticks': [256, 512, 1024, 2048, 4096, 8192]},
                 'y': {'label': 'TFLOPS', 'ticks': [0, 25, 50, 75, 100, 125], 'unit': 'TFLOPS'},
                 'refs': [{'y': 61.7, 'label': '表 61.7'}, {'y': 123.5, 'label': '表 123.5'}],
                 'series': [{'name': 'cuBLAS bf16', 'slot': 1, 'pts': [[r['n'], r['torch_bf16_tflops']] for r in rows]},
                            {'name': 'Triton bf16', 'slot': 2, 'pts': [[r['n'], r['tri_bf16_tflops']] for r in rows]},
                            {'name': 'Triton fp16→fp16', 'slot': 3, 'pts': [[r['n'], r['tri_fp16acc16_tflops']] for r in rows]}], 'endlabels': False,
                 'table': {'cols': ['n', 'cuBLAS bf16', 'cuBLAS fp16', 'Triton bf16', 'Triton fp16→fp32', 'Triton fp16→fp16', 'Triton fp8→fp32', 'SM MHz'],
                           'rows': [[r['n'], f"{r['torch_bf16_tflops']:.1f}", f"{r['torch_fp16_tflops']:.1f}", f"{r['tri_bf16_tflops']:.1f}",
                                     f"{r['tri_fp16acc32_tflops']:.1f}", f"{r['tri_fp16acc16_tflops']:.1f}", f"{r.get('tri_fp8_tflops', 0):.1f}", r['sm_mhz']] for r in rows]}}
    F['mmsq_rows'] = rows

d = load('attn')
if d:
    metas.append(d['meta'])
    rows = d['rows']
    C['attn'] = {'title': '注意の前向きの速さ（16 頭、d=64、fp16）', 'sub': '計算量 4·N²·d·頭数 を時間で割った値',
                 'x': {'label': '系列の長さ N', 'log': True, 'fmt': 'pow2', 'ticks': [512, 1024, 2048, 4096, 8192, 16384]},
                 'y': {'label': 'TFLOPS', 'ticks': [0, 20, 40, 60, 80], 'unit': 'TFLOPS'},
                 'refs': [{'y': 61.7, 'label': '表 61.7'}],
                 'series': [{'name': 'Triton', 'slot': 1, 'pts': [[r['N'], r['triton_tflops']] for r in rows]},
                            {'name': 'PyTorch SDPA', 'slot': 3, 'pts': [[r['N'], r['sdpa_tflops']] for r in rows]},
                            {'name': '素直な実装', 'slot': 2, 'pts': [[r['N'], r.get('naive_tflops')] for r in rows if r.get('naive_tflops')]}], 'endlabels': False}
    F['attn_rows'] = rows
    F['attn_maxerr'] = f"{max(r['maxerr'] for r in rows):.1e}"
    F['attn_table'] = table(['N', 'Triton ms', 'SDPA ms', '素直 ms', '素直が余分に使うメモリ', 'Triton の設定 BM/BN/warp/段'],
                            [[n(r['N']), f"{r['triton_ms']:.2f}", f"{r['sdpa_ms']:.2f}", f"{r['naive_ms']:.2f}" if 'naive_ms' in r else '—',
                              f"{r['naive_extra_mib'] / 1024:.2f} GiB" if 'naive_extra_mib' in r else '（測らず）', '/'.join(map(str, r['triton_cfg']))] for r in rows],
                            num=[True, True, True, True, True, False])

# クロック
clk = []
for m in metas:
    for k in ('start', 'end'):
        try:
            clk.append(int(float(m[k]['sm_mhz'])))
        except (KeyError, ValueError):
            pass
for r in (F.get('mmsq_rows') or []):
    clk.append(int(float(r['sm_mhz'])))
busy = [c for c in clk if c > 1500]
if busy:
    F['clock_range'] = f'{min(busy):,}〜{max(busy):,}'
F['measured_when'] = sorted(m['when'] for m in metas)[-1] if metas else ''

(ROOT / 'data/facts.json').write_text(json.dumps({k: v for k, v in F.items()}, ensure_ascii=False, indent=1, default=str))
(ROOT / 'data/charts.json').write_text(json.dumps(C, ensure_ascii=False))
print('facts', len(F), 'charts', list(C))
