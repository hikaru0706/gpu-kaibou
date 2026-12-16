#!/usr/bin/env python3
"""src/<slug>.html（本文だけ）に、頭・メニュー・前後のページ・足を付けて public/ に書き出す。
本文の {{v:名前}} は data/facts.json の値、{{chart:名前}} は tools/charts.py の図に置きかえる。
各原稿の先頭は <!--title: …--> <!--desc: …-->。最後に ops の seo.py を走らせる（--no-seo で飛ばす）。"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / 'tools'))
import charts  # noqa: E402

PUB = ROOT / 'public'
SITE = 'https://gpu-kaibou.web.app'
NAME = 'GPU 解剖ノート'
SUB = 'Triton のカーネルで RTX 5070 の中を読む'
# (slug, メニューの名前, ページの短い名前)
ORDER = [('index', 'トップ', '全体の地図'), ('jikkou', '実行', '実行のしくみ'), ('memory', 'メモリ', 'メモリ'),
         ('softmax', 'softmax', '集める計算'), ('gyouretsu', '行列積', '行列積と Tensor Core'),
         ('compiler', 'コンパイラ', 'コンパイラの中'), ('attention', 'Attention', 'FlashAttention'),
         ('yomu', '読む順', '読む順と教材')]
HEAD = (ROOT / 'src/_head.html').read_text(encoding='utf-8')


def url(slug):
    return '/' if slug == 'index' else f'/{slug}'


def header(cur):
    links = ''.join(f'<a href="{url(s)}"{" aria-current=\"page\"" if s == cur else ""}>{n}</a>' for s, n, _ in ORDER)
    return (f'<header class="site"><div class="wrap"><a class="logo" href="/">{NAME}<span>RTX 5070 · GB205 · sm_120</span></a>'
            f'<nav>{links}</nav></div></header>')


def pager(cur):
    i = [s for s, _, _ in ORDER].index(cur)
    prev = f'<a href="{url(ORDER[i - 1][0])}"><small>← 前へ</small>{ORDER[i - 1][2]}</a>' if i > 0 else '<span></span>'
    nxt = f'<a class="next" href="{url(ORDER[i + 1][0])}"><small>次へ →</small>{ORDER[i + 1][2]}</a>' if i + 1 < len(ORDER) else ''
    return f'<nav class="pager">{prev}{nxt}</nav>'


FOOTER = ('<footer><div class="wrap"><p><b>' + NAME + '</b> ・ 計測は RTX 5070（GB205、sm_120、ドライバ 580）・Triton 3.6.0・PyTorch 2.11（CUDA 13.0）で行いました。'
          'コンパイルの各段は、このサイトのカーネルを Triton 3.6.0 で sm_120 向けにコンパイルしたものをそのまま載せています。'
          '仕様の数字は NVIDIA の公開資料（RTX Blackwell GPU Architecture ホワイトペーパー、CUDA C++ Programming Guide、PTX ISA 8.7）と、ドライバに問い合わせた値です。'
          '測った数字と、資料の数字は分けて書いています。</p>'
          '<p>関連：<a href="https://manabi-no-note.web.app/lab/gpu/">GPU の山</a>（ブラウザで帯域を測る）・'
          '<a href="https://manabi-no-note.web.app/lab/ptx/">PTX を 1 行ずつ読む</a>・'
          '<a href="https://manabi-no-note.web.app/sentan/gpu">先端技術ノート GPU</a>・'
          '<a href="https://rtmdet-note.web.app/">RTMDet を読む</a></p></div></footer>')


def split_top(tex, sep='\\qquad'):
    """\\qquad で並べた式を、波かっこ・\\begin…\\end の外側でだけ切る"""
    parts, depth, env, i, start = [], 0, 0, 0, 0
    while i < len(tex):
        if tex.startswith('\\begin{', i) or (tex.startswith('\\left', i) and not tex[i + 5:i + 6].isalpha()): env += 1
        elif tex.startswith('\\end{', i) or (tex.startswith('\\right', i) and not tex[i + 6:i + 7].isalpha()): env -= 1
        c = tex[i]
        if c == '\\' and i + 1 < len(tex) and tex[i + 1] in '{}':
            i += 2; continue
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        elif depth == 0 and env == 0 and tex.startswith(sep, i) and not tex[i + len(sep):i + len(sep) + 1].isalpha():
            parts.append(tex[start:i]); i += len(sep); start = i; continue
        i += 1
    parts.append(tex[start:])
    return [q.strip() for q in parts if q.strip()]


def eq_rows(body):
    def one_div(m):
        rows = []
        for tex in re.findall(r'\$\$(.*?)\$\$', m.group(1), re.S):
            rows.append('<div class="eqrow">' + ' '.join(f'$${q}$$' for q in split_top(tex)) + '</div>')
        return '<div class="eq">' + ''.join(rows) + '</div>'
    return re.sub(r'<div class="eq">(.*?)</div>', one_div, body, flags=re.S)


def fill(body, facts, slug):
    missing = []

    def v(m):
        k = m.group(1)
        if k not in facts:
            missing.append(k)
            return '<span class="tbd">計測中</span>'
        return str(facts[k])

    body = re.sub(r'\{\{v:([\w.]+)\}\}', v, body)

    def ch(m):
        try:
            return charts.render(m.group(1))
        except KeyError as e:
            missing.append(f'chart:{m.group(1)}:{e}')
            return '<p class="tbd">（図は計測が済んでから）</p>'

    body = re.sub(r'\{\{chart:([\w]+)\}\}', ch, body)
    if missing:
        print(f'  {slug}: 値なし {sorted(set(missing))}')
    return body


def write(slug, text):
    out = PUB / ('index.html' if slug == 'index' else f'{slug}.html')
    old = out.read_text(encoding='utf-8') if out.exists() else ''
    for k in re.findall(r'<nav class="sister-sites".*?</nav>', old, re.S):
        text = text.replace('</body>', k + '</body>', 1)
    for k in re.findall(r'<script async src="https://unei-dash\.web\.app/pv\.js"[^>]*></script>', old):
        text = text.replace('</body>', k + '\n</body>', 1)
    out.write_text(text, encoding='utf-8')


def build(seo=True):
    fp = ROOT / 'data/facts.json'
    facts = json.loads(fp.read_text()) if fp.exists() else {}
    for slug, _, short in ORDER:
        src = (ROOT / 'src' / f'{slug}.html').read_text(encoding='utf-8')
        meta = dict(re.findall(r'<!--(title|desc): (.*?)-->', src))
        body = re.sub(r'<!--(title|desc): .*?-->\n?', '', src)
        body = eq_rows(fill(body, facts, slug))
        title = meta['title'] if slug == 'index' else f'{meta["title"]}｜{NAME}'
        html = f'''<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{meta['desc']}">
<link rel="canonical" href="{SITE}{url(slug)}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{meta['desc']}">
<meta property="og:type" content="{'website' if slug == 'index' else 'article'}">
<meta property="og:url" content="{SITE}{url(slug)}">
<meta property="og:image" content="{SITE}/og.png">
{HEAD}</head>
<body>
{header(slug)}
<main class="wrap">
{body}
{pager(slug)}
</main>
{FOOTER}
<script src="/charts.js" defer></script>
</body>
</html>
'''
        write(slug, html)
    print('built', len(ORDER), 'pages')
    if seo:
        subprocess.run([sys.executable, str(pathlib.Path.home() / 'personal/hikaru-apps-ops/scripts/seo.py'), str(PUB),
                        '--base', SITE, '--name', NAME, '--color', '#9a4a1c', '--sub', SUB, '--noslash'], check=True)


if __name__ == '__main__':
    build(seo='--no-seo' not in sys.argv)
