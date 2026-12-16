"""GPU を使わずに、各カーネルを sm_120 向けにコンパイルして、各段（TTIR・TTGIR・LLVM IR・PTX・SASS）を data/ir/ に書き出す。
python -I tools/dump.py   （torch・triton の入った venv で）"""
import json, os, pathlib, re, subprocess, sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
import kernels as K  # noqa: E402

OUT = ROOT / 'data/ir'
OUT.mkdir(parents=True, exist_ok=True)
BIN = pathlib.Path(triton.__file__).parent / 'backends/nvidia/bin'


def src(fn, sig, cx, nodiv=('steps', 'start')):
    # JIT で起動するときと同じく、ポインタと 16 で割り切れる整数には「16 の倍数」の印を付ける
    names = list(sig)
    attrs = {(names.index(n),): [['tt.divisibility', 16]] for n in names
             if sig[n].startswith('*') or (sig[n] == 'i32' and n not in nodiv)}
    return triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=cx, attrs=attrs)


JOBS = {
    'add': (K.add_kernel, {'x_ptr': '*fp32', 'y_ptr': '*fp32', 'out_ptr': '*fp32', 'n': 'i32', 'BLOCK': 'constexpr'},
            {'BLOCK': 1024}, {'num_warps': 4}),
    'chase': (K.chase_kernel, {'p_ptr': '*i32', 'out_ptr': '*i32', 'steps': 'i32', 'start': 'i32'}, {}, {'num_warps': 1}),
    'softmax': (K.softmax_kernel, {'out_ptr': '*fp32', 'in_ptr': '*fp32', 'in_stride': 'i32', 'out_stride': 'i32',
                                   'n_cols': 'i32', 'BLOCK': 'constexpr'}, {'BLOCK': 1024}, {'num_warps': 4}),
    'matmul': (K.matmul_kernel, {'a_ptr': '*bf16', 'b_ptr': '*bf16', 'c_ptr': '*bf16', 'M': 'i32', 'N': 'i32', 'K': 'i32',
                                 'stride_am': 'i32', 'stride_ak': 'constexpr', 'stride_bk': 'i32', 'stride_bn': 'constexpr',
                                 'stride_cm': 'i32', 'stride_cn': 'constexpr', 'BM': 'constexpr', 'BN': 'constexpr',
                                 'BK': 'constexpr', 'GROUP_M': 'constexpr', 'ACC16': 'constexpr'},
               {'stride_ak': 1, 'stride_bn': 1, 'stride_cn': 1, 'BM': 128, 'BN': 128, 'BK': 64, 'GROUP_M': 8, 'ACC16': False},
               {'num_warps': 8, 'num_stages': 3}),
    'attn': (K.attn_kernel, {'Q': '*fp16', 'K': '*fp16', 'V': '*fp16', 'O': '*fp16', 'sm_scale': 'fp32', 'stride_h': 'i32',
                             'stride_n': 'i32', 'N_CTX': 'i32', 'D': 'constexpr', 'BM': 'constexpr', 'BN': 'constexpr'},
             {'D': 64, 'BM': 128, 'BN': 64}, {'num_warps': 4, 'num_stages': 3}),
}


def compile_one(name, arch=120, extra=None):
    fn, sig, cx, opt = JOBS[name.replace('_nodiv', '')]
    cx = dict(cx, **(extra or {}))
    nodiv = ('steps', 'start', 'n_cols') if name.endswith('_nodiv') else ('steps', 'start')
    k = triton.compile(src(fn, sig, cx, nodiv), target=GPUTarget('cuda', arch, 32), options=opt)
    return k


def sass_of(cubin_path):
    r = subprocess.run([str(BIN / 'cuobjdump'), '-sass', str(cubin_path)], capture_output=True, text=True, check=True)
    lines = []
    for ln in r.stdout.splitlines():
        m = re.match(r'\s*/\*([0-9a-f]{4})\*/\s+(.*?)\s*;?\s*/\*', ln)
        if m:
            lines.append(f'/*{m.group(1)}*/ {m.group(2).rstrip(" ;")}')
    return '\n'.join(lines)


def regs_of(cubin_path):
    r = subprocess.run([str(BIN / 'cuobjdump'), '-res-usage', str(cubin_path)], capture_output=True, text=True, check=True)
    m = re.search(r'REG:(\d+)', r.stdout)
    return int(m.group(1)) if m else None


def opcounts(sass):
    c = {}
    for ln in sass.splitlines():
        op = ln.split(' ', 1)[1] if ' ' in ln else ''
        op = re.sub(r'^@!?U?P[T0-9]+\s+', '', op).split(' ')[0]
        c[op] = c.get(op, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def main():
    summary = {'triton': triton.__version__}
    for name in list(JOBS) + ['softmax_nodiv']:
        k = compile_one(name)
        d = OUT / name
        d.mkdir(exist_ok=True)
        for st in ('ttir', 'ttgir', 'llir', 'ptx'):
            (d / f'{name}.{st}').write_text(k.asm[st])
        cub = d / f'{name}.cubin'
        cub.write_bytes(k.asm['cubin'])
        sass = sass_of(cub)
        (d / f'{name}.sass').write_text(sass)
        summary[name] = {'shared': k.metadata.shared, 'num_warps': k.metadata.num_warps,
                         'num_stages': JOBS[name.replace('_nodiv', '')][3].get('num_stages'), 'regs': regs_of(cub),
                         'lines': {st: k.asm[st].count('\n') for st in ('ttir', 'ttgir', 'llir', 'ptx')} | {'sass': sass.count('\n') + 1},
                         'ops': opcounts(sass), 'const': JOBS[name.replace('_nodiv', '')][2]}
        print(name, summary[name]['shared'], 'B smem,', summary[name]['regs'], 'regs,', summary[name]['lines'])
    # 同じ行列積を他の世代向けにも：命令がどう変わるか（sm_80 Ampere・sm_89 Ada・sm_90 Hopper・sm_120 家庭用 Blackwell）
    gens = {}
    for arch in (80, 89, 90, 120):
        try:
            k = compile_one('matmul', arch)
            cub = OUT / f'matmul/matmul_sm{arch}.cubin'
            cub.write_bytes(k.asm['cubin'])
            sass = sass_of(cub)
            (OUT / f'matmul/matmul_sm{arch}.sass').write_text(sass)
            ptx = k.asm['ptx']
            gens[arch] = {'shared': k.metadata.shared, 'regs': regs_of(cub),
                          'mma_ptx': sorted(set(re.findall(r'\b(w?gmma\.\S+|mma\.sync\.\S+|tcgen05\.mma\S*)', ptx))),
                          'copy_ptx': sorted(set(re.findall(r'\b(cp\.async(?:\.bulk)?(?:\.tensor)?\.[\w.:]+)', ptx))),
                          'ldmatrix': sorted(set(re.findall(r'\b(ldmatrix\.\S+)', ptx))),
                          'sass_top': dict(list(opcounts(sass).items())[:14])}
            print('matmul sm', arch, gens[arch]['shared'], gens[arch]['mma_ptx'][:2], gens[arch]['copy_ptx'][:2])
        except Exception as e:  # noqa: BLE001
            gens[arch] = {'error': f'{type(e).__name__}: {e}'[:300]}
            print('matmul sm', arch, 'error', e)
    summary['matmul_gens'] = gens
    # 段数を変えると共有メモリはどう変わるか（sm_120、128/128/64、bf16）
    stages = {}
    for S in (1, 2, 3, 4, 5):
        fn, sig, cx, opt = JOBS['matmul']
        k = triton.compile(src(fn, sig, cx), target=GPUTarget('cuda', 120, 32), options=dict(opt, num_stages=S))
        stages[S] = k.metadata.shared
    summary['matmul_stages_smem'] = stages
    print('stages', stages)
    (ROOT / 'data/ir/summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
