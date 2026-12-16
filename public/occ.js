// 占有率の計算機（sm_120 の上限）。式はページの本文と同じ。プリセットは実物のカーネル（window.OCC_PRESETS）。
(function () {
  var SM = { warps: 48, blocks: 24, regsPerPart: 16384, parts: 4, regUnit: 256, smem: 102400, reserved: 1024, smemUnit: 128, maxRegs: 255, maxThreads: 1024 };
  function calc(w, r, s) {
    var lim = [];
    lim.push(['ブロック数の上限', SM.blocks]);
    lim.push(['warp の上限（48）', Math.floor(SM.warps / w)]);
    var rw = Math.ceil(r * 32 / SM.regUnit) * SM.regUnit;
    var perPart = Math.floor(SM.regsPerPart / rw);
    lim.push(['レジスタ', Math.floor(perPart * SM.parts / w)]);
    var st = Math.ceil((s + SM.reserved) / SM.smemUnit) * SM.smemUnit;
    lim.push(['共有メモリ', s > 101376 ? 0 : Math.floor(SM.smem / st)]);
    var b = Math.min.apply(null, lim.map(function (x) { return x[1]; }));
    if (w * 32 > SM.maxThreads || r > SM.maxRegs) b = 0;
    return { lim: lim, b: b, rw: rw, st: st };
  }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function render() {
    var w = +document.getElementById('oc-w').value || 1, r = +document.getElementById('oc-r').value || 1, s = +document.getElementById('oc-s').value || 0;
    var o = calc(w, r, s), out = document.getElementById('oc-out');
    out.textContent = '';
    var bars = el('div', 'bars'), max = 24;
    o.lim.forEach(function (x) {
      bars.appendChild(el('span', '', x[0]));
      var bar = el('div', 'bar' + (x[1] === o.b ? ' min' : '')), i = el('i');
      i.style.width = Math.min(100, x[1] / max * 100) + '%'; bar.appendChild(i); bars.appendChild(bar);
      bars.appendChild(el('span', 'v', x[1] + ' 個'));
    });
    out.appendChild(bars);
    var v = el('div', 'verdict');
    var warps = o.b * w;
    v.appendChild(document.createTextNode('1 SM に '));
    v.appendChild(el('b', '', o.b + ' ブロック（' + warps + ' warp）'));
    v.appendChild(document.createTextNode('、占有率 '));
    v.appendChild(el('b', '', Math.round(warps / 48 * 100) + '%'));
    var why = o.lim.filter(function (x) { return x[1] === o.b; }).map(function (x) { return x[0]; }).join('・');
    v.appendChild(document.createTextNode('。決めているのは ' + why + '。warp あたりのレジスタ ' + o.rw + ' 個、ブロックあたりの共有メモリ ' + o.st.toLocaleString('ja-JP') + ' B（予約 1 KiB 込み）。'));
    out.appendChild(v);
  }
  function init() {
    var box = document.getElementById('oc-presets');
    (window.OCC_PRESETS || []).forEach(function (p) {
      var b = el('button', '', p.name);
      b.type = 'button';
      b.addEventListener('click', function () {
        document.getElementById('oc-w').value = p.w; document.getElementById('oc-r').value = p.r; document.getElementById('oc-s').value = p.s;
        box.querySelectorAll('button').forEach(function (x) { x.setAttribute('aria-pressed', 'false'); });
        b.setAttribute('aria-pressed', 'true'); render();
      });
      box.appendChild(b);
    });
    ['oc-w', 'oc-r', 'oc-s'].forEach(function (id) { document.getElementById(id).addEventListener('input', render); });
    render();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
