// グラフのホバー：線は縦の線が近い x に吸いつき、その x の全系列を出す。散布図はいちばん近い点を出す。
(function () {
  function fmt(v, kind) {
    if (v === null || v === undefined) return '—';
    if (kind === 'kib') return v >= 1048576 ? (v / 1048576) + ' GiB' : v >= 1024 ? (v / 1024) + ' MiB' : v + ' KiB';
    if (kind === 'int' || kind === 'pow2') return Math.round(v).toLocaleString('ja-JP');
    var a = Math.abs(v);
    if (a >= 100) return Math.round(v).toLocaleString('ja-JP');
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }
  function row(tip, color, value, name) {
    var r = document.createElement('div'); r.className = 'r';
    var i = document.createElement('i'); i.style.borderColor = color; r.appendChild(i);
    var b = document.createElement('b'); b.textContent = value; r.appendChild(b);
    var s = document.createElement('span'); s.textContent = name; r.appendChild(s);
    tip.appendChild(r);
  }
  document.querySelectorAll('figure.chart').forEach(function (fig) {
    var d = JSON.parse(fig.querySelector('script.cd').textContent);
    var svg = fig.querySelector('svg'), tip = fig.querySelector('.tip'), xh = svg.querySelector('.xh'), hit = svg.querySelector('.hit');
    function toLocal(ev) {
      var pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
      return pt.matrixTransform(svg.getScreenCTM().inverse());
    }
    function place(px, py) {
      var r = svg.getBoundingClientRect(), fr = fig.getBoundingClientRect(), k = r.width / d.W;
      var left = r.left - fr.left + px * k + 14, top = r.top - fr.top + py * k - 10;
      tip.style.display = 'block';
      if (left + tip.offsetWidth > fig.clientWidth) left = r.left - fr.left + px * k - tip.offsetWidth - 14;
      tip.style.left = Math.max(0, left) + 'px'; tip.style.top = Math.max(0, top) + 'px';
    }
    function show(ev) {
      var p = toLocal(ev); tip.textContent = '';
      if (d.kind === 'scatter') {
        var best = null, bd = 1e9;
        d.series.forEach(function (s) { s.pts.forEach(function (q) { if (q[3] === null) return; var dd = Math.hypot(q[2] - p.x, q[3] - p.y); if (dd < bd) { bd = dd; best = [s, q]; } }); });
        if (!best || bd > 40) { tip.style.display = 'none'; return; }
        var x = document.createElement('div'); x.className = 'x'; x.textContent = best[1][4] || (d.xname + ' ' + fmt(best[1][0], d.xfmt)); tip.appendChild(x);
        row(tip, best[0].c, fmt(best[1][1], d.yfmt) + ' ' + d.yunit, best[0].name);
        place(best[1][2], best[1][3]); return;
      }
      var xsAll = [];
      d.series.forEach(function (s) { s.pts.forEach(function (q) { xsAll.push(q); }); });
      var near = xsAll.reduce(function (a, q) { return Math.abs(q[2] - p.x) < Math.abs(a[2] - p.x) ? q : a; });
      xh.setAttribute('x1', near[2]); xh.setAttribute('x2', near[2]); xh.style.display = '';
      var hx = document.createElement('div'); hx.className = 'x'; hx.textContent = d.xname + ' ' + fmt(near[0], d.xfmt); tip.appendChild(hx);
      d.series.forEach(function (s) {
        var q = s.pts.filter(function (q) { return q[0] === near[0]; })[0];
        if (q) row(tip, s.c, fmt(q[1], d.yfmt) + ' ' + d.yunit, s.name);
      });
      place(near[2], p.y);
    }
    function hide() { tip.style.display = 'none'; xh.style.display = 'none'; }
    hit.addEventListener('pointermove', show);
    hit.addEventListener('pointerleave', hide);
    hit.setAttribute('tabindex', '0');
  });
})();
