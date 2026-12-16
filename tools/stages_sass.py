# 行列積（128×128×64・warp 8）を段数 1〜3 でコンパイルし、ループの中の命令とレジスタを数える（GPU 不要）
# 使い方: ~/personal/gpu-portfolio/.venv/bin/python -I tools/stages_sass.py
import sys, collections, re, pathlib
sys.path.insert(0, 'tools')
import dump
for s in (1, 2, 3):
    k = dump.JOBS['matmul']
    fn, sig, cx, opt = k
    import triton
    from triton.backends.compiler import GPUTarget
    o = dict(opt); o['num_stages'] = s
    kk = triton.compile(dump.src(fn, sig, cx), target=GPUTarget('cuda', 120, 32), options=o)
    p = pathlib.Path(f'data/ir/matmul/matmul_stages{s}.cubin'); p.write_bytes(kk.asm['cubin'])
    sass = dump.sass_of(p).splitlines()
    # 後ろ向きの分岐でループを探す
    addr = [int(re.match(r"/\*([0-9a-f]+)", l).group(1), 16) for l in sass]
    loops = []
    for i, l in enumerate(sass):
        m = re.search(r'BRA\s+(?:`?\(?\.L_x_\d+\)?|0x([0-9a-f]+))', l)
        m2 = re.search(r'BRA\S*\s.*?0x([0-9a-f]+)', l)
        if m2 and int(m2.group(1), 16) < addr[i]:
            loops.append((int(m2.group(1), 16), addr[i]))
    print('stages', s, 'smem', kk.metadata.shared, 'regs', dump.regs_of(p), 'loops', [(hex(a), hex(b)) for a, b in loops])
    for a, b in loops:
        body = [l for l in sass if a <= int(re.match(r"/\*([0-9a-f]+)", l).group(1), 16) <= b]
        c = collections.Counter(re.sub(r'^/\*\w+\*/\s+(@!?U?P\w+\s+)?', '', l).split()[0] for l in body)
        print('  ', len(body), {k: v for k, v in c.most_common() if k.split('.')[0] in ('HMMA', 'LDSM', 'LDGSTS', 'LDG', 'STS', 'BAR', 'DEPBAR', 'LDS')})
