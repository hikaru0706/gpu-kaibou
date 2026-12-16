"""data/charts.json（tools/facts.py が作る）の図を、静的な SVG ＋ ホバー用の JSON ＋ 表に書き出す。
線は 2px、点は r=4 で紙の色の輪、目盛りは細い実線、参照線（仕様の上限など）は破線で名前と数字つき。"""
import html, json, math, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
COL = {1: '#257de0', 2: '#f47230', 3: '#00b894', 0: '#1d2125'}
W, H = 720, 300
ML, MR, MT, MB = 58, 118, 26, 42


def fmt(v, kind):
    if v is None:
        return '—'
    if kind == 'kib':
        if v >= 1048576: return f'{v / 1048576:g} GiB'
        if v >= 1024: return f'{v / 1024:g} MiB'
        return f'{v:g} KiB'
    if kind == 'int':
        return f'{int(round(v)):,}'
    if kind == 'pow2':
        return f'{int(v):,}'
    if isinstance(v, float):
        a = abs(v)
        if a >= 100: return f'{v:,.0f}'
        if a >= 10: return f'{v:.1f}'
        if a >= 1: return f'{v:.2f}'
        return f'{v:.3f}'
    return str(v)


def scale(lo, hi, a, b, log):
    if log:
        lo, hi = math.log(lo), math.log(hi)
        return lambda v: a + (math.log(v) - lo) / (hi - lo) * (b - a)
    return lambda v: a + (v - lo) / (hi - lo) * (b - a)


def render(name):
    spec = json.loads((ROOT / 'data/charts.json').read_text())[name]
    x, y = spec['x'], spec['y']
    xs = [p[0] for s in spec['series'] for p in s['pts']]
    ys = [p[1] for s in spec['series'] for p in s['pts'] if p[1] is not None]
    xlo, xhi = x.get('min', min(xs)), x.get('max', max(xs))
    ylo = y.get('min', 0 if not y.get('log') else min(ys))
    yhi = y.get('max', max(ys + [r['y'] for r in spec.get('refs', [])]) * 1.05)
    if not y.get('log'):  # 目盛りは実際の値から決める（測る前に決めた目盛りは使わない）
        raw = (yhi - ylo) / 5
        mag = 10 ** math.floor(math.log10(raw))
        step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
        y['ticks'] = [round(ylo + i * step, 10) for i in range(int((yhi - ylo) / step + 1e-9) + 1)]
        if 'max' not in y:
            yhi = max(yhi, y['ticks'][-1])
    sx = scale(xlo, xhi, ML, W - MR, x.get('log'))
    sy = scale(ylo, yhi, H - MB, MT, y.get('log'))
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(spec["title"])}">']
    for t in y['ticks']:
        out.append(f'<line class="gl" x1="{ML}" x2="{W - MR}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>'
                   f'<text x="{ML - 8}" y="{sy(t) + 4:.1f}" text-anchor="end">{fmt(t, y.get("fmt"))}</text>')
    for t in x['ticks']:
        out.append(f'<line class="gl" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{MT}" y2="{H - MB}" opacity=".6"/>'
                   f'<text x="{sx(t):.1f}" y="{H - MB + 16}" text-anchor="middle">{fmt(t, x.get("fmt"))}</text>')
    out.append(f'<line class="ax" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/>')
    out.append(f'<text x="{(ML + W - MR) / 2:.0f}" y="{H - 6}" text-anchor="middle" class="lab">{html.escape(x["label"])}</text>')
    out.append(f'<text x="{ML}" y="{MT - 8}" class="lab" text-anchor="start">{html.escape(y["label"])}</text>')
    for r in spec.get('vrefs', []):
        px = sx(r['x'])
        out.append(f'<line class="ref" x1="{px:.1f}" x2="{px:.1f}" y1="{MT}" y2="{H - MB}"/>'
                   f'<text x="{px + 5:.1f}" y="{MT + 11}" class="lab" style="font-size:11px">{html.escape(r["label"])}</text>')
    for r in spec.get('refs', []):
        py = sy(r['y'])
        out.append(f'<line class="ref" x1="{ML}" x2="{W - MR}" y1="{py:.1f}" y2="{py:.1f}"/>'
                   f'<text x="{W - MR + 6}" y="{py + 4:.1f}" class="lab" style="font-size:11px">{html.escape(r["label"])}</text>')
    kind = spec.get('kind', 'line')
    ends = []
    for s in spec['series']:
        c = COL[s.get('slot', 1)]
        pts = [(sx(p[0]), sy(p[1])) for p in s['pts'] if p[1] is not None]
        if kind == 'line' and len(pts) > 1:
            d = ' '.join(f'{"M" if i == 0 else "L"}{px:.1f},{py:.1f}' for i, (px, py) in enumerate(pts))
            if s.get('step'):
                d = 'M' + ' '.join(f'{pts[i][0]:.1f},{pts[i][1]:.1f} {pts[i + 1][0]:.1f},{pts[i][1]:.1f}' for i in range(len(pts) - 1))
                d += f' {pts[-1][0]:.1f},{pts[-1][1]:.1f}'
            out.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'
                       f'{" stroke-dasharray=\"2 4\"" if s.get("dash") else ""}/>')
        r = 4 if kind == 'line' else 4.5
        if kind == 'scatter' or s.get('dots', True):
            for px, py in pts:
                out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{c}" stroke="#fbfaf6" stroke-width="2"/>')
        if kind == 'line' and pts and spec.get('endlabels', True):
            ends.append([pts[-1][1], s['name'], pts[-1][0]])
    # 線の端の名前（重なったら少しずらす。重なりが大きいときは凡例に任せる）
    ends.sort()
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 14:
            ends[i][0] = ends[i - 1][0] + 14
    for py, nm, px in ends:
        out.append(f'<text x="{px + 8:.1f}" y="{py + 4:.1f}" class="lab">{html.escape(nm)}</text>')
    out.append(f'<line class="xh" x1="0" x2="0" y1="{MT}" y2="{H - MB}" style="display:none"/>')
    out.append(f'<rect class="hit" x="{ML}" y="{MT}" width="{W - MR - ML}" height="{H - MB - MT}" fill="transparent"/>')
    out.append('</svg>')
    data = {'kind': kind, 'W': W, 'H': H, 'xfmt': x.get('fmt'), 'yfmt': y.get('fmt'), 'yunit': y.get('unit', ''), 'xname': x['label'],
            'series': [{'name': s['name'], 'c': COL[s.get('slot', 1)], 'pts': [[a, b, sx(a), sy(b) if b is not None else None, *(p[2:] if len(p) > 2 else [])]
                                                                           for p in s['pts'] for a, b in [p[:2]]]} for s in spec['series']]}
    legend = ''
    if len(spec['series']) > 1 or kind == 'scatter':
        legend = '<div class="legend">' + ''.join(
            f'<span><i class="{"dot" if kind == "scatter" else ""}" style="{"background" if kind == "scatter" else "border-color"}:{COL[s.get("slot", 1)]}"></i>{html.escape(s["name"])}</span>'
            for s in spec['series']) + '</div>'
    tbl = spec.get('table')
    table = ''
    if tbl:
        table = ('<details><summary>表で見る</summary><div class="tablewrap"><table><thead><tr>' +
                 ''.join(f'<th{" class=num" if i else ""}>{html.escape(c)}</th>' for i, c in enumerate(tbl['cols'])) + '</tr></thead>' +
                 ''.join('<tr>' + ''.join(f'<td{" class=num" if i else ""}>{html.escape(str(v))}</td>' for i, v in enumerate(row)) + '</tr>'
                         for row in tbl['rows']) + '</table></div></details>')
    return (f'<figure class="chart" data-chart="{name}"><p class="ttl">{html.escape(spec["title"])}</p>'
            f'<p class="sub">{html.escape(spec.get("sub", ""))}</p>{legend}{"".join(out)}'
            f'<script type="application/json" class="cd">{json.dumps(data, ensure_ascii=False)}</script>'
            f'<div class="tip" role="status"></div>{table}</figure>')
