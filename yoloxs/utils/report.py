"""训练结束后生成自包含的静态看板 `训练看板.html`（单文件，无外部依赖）。

设计：
- **纯 Python 生成 SVG 图表**，页面里没有 canvas/JS/CDN，双击 `file://` 直接打开；
- 数据来自同目录的 `metrics.jsonl` / `train.log` / `metrics.csv`，全部内联进 HTML；
- 内容：概览 KPI、损失曲线、iou/obj/cls 三条独立坐标的曲线、mAP 曲线、每类 AP 表、
  每轮耗时表、运行日志尾部、训练配置；
- 训练结束时由 `Trainer` 自动调用，也可用 `scripts/make_report.py` 事后补生成。
"""

import html
import itertools
import json
import math
import time
from pathlib import Path

__all__ = ["build_static_report", "REPORT_NAME"]

REPORT_NAME = "训练看板.html"

_grad_seq = itertools.count(1)  # SVG 渐变 id 计数，保证同一页面内 id 不重复

REPORT_NAME = "训练看板.html"

COLORS = {
    "total": "#0071e3",
    "iou": "#34c759",
    "obj": "#ff9500",
    "cls": "#af52de",
    "map50": "#0071e3",
    "map": "#34c759",
}

CSS = """
:root{
--bg:#f5f5f7;--surface:#fff;--soft:#fafafc;
--text:#1d1d1f;--text2:#6e6e73;--text3:#8e8e93;
--hairline:rgba(0,0,0,.07);--hairline2:#e8e8ed;
--blue:#0071e3;--green:#248a3d;--orange:#a05a00;--red:#d70015;
--radius-lg:20px;--radius:14px;--radius-sm:10px;
--shadow:0 1px 1px rgba(0,0,0,.03),0 10px 30px -18px rgba(0,0,0,.22)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);-webkit-font-smoothing:antialiased;
font:14px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:26px 22px 40px;display:flex;flex-direction:column;gap:16px}

/* 顶栏 */
.topbar{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:2px 4px}
.brand{display:flex;align-items:center;gap:11px;min-width:0}
.brand-mark{width:30px;height:30px;border-radius:9px;flex:none;display:flex;
align-items:center;justify-content:center;
background:linear-gradient(150deg,#0a84ff,#0060d1);box-shadow:0 4px 12px -4px rgba(0,113,227,.55)}
.brand-mark svg{display:block}
.brand-title{font-size:16px;font-weight:600;letter-spacing:-.01em;line-height:1.25}
.brand-sub{font-size:12px;color:var(--text3);line-height:1.4;max-width:420px;
white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.topbar-right{margin-left:auto;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.stamp{font-size:12px;color:var(--text3);font-variant-numeric:tabular-nums}

/* 状态胶囊 */
.badge{font-size:11.5px;font-weight:600;letter-spacing:.02em;padding:4px 11px;
border-radius:999px;background:#f2f2f5;color:var(--text2);white-space:nowrap}
.s-running{background:#e8f8ec;color:#1a7f37}
.s-finished{background:#e9f2ff;color:#0b5fbf}
.s-failed,.s-dead{background:#fdecec;color:#c1121f}
.s-killed{background:#fff4e5;color:#9a5b00}
.s-unknown{background:#f2f2f5;color:#6e6e73}

/* 卡片 */
.card{background:var(--surface);border:1px solid var(--hairline);border-radius:var(--radius-lg);
box-shadow:var(--shadow);padding:22px 24px}
.card-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;
margin-bottom:12px;flex-wrap:wrap}
.card-title{font-size:13.5px;font-weight:600;letter-spacing:-.005em}
.card-note{font-size:12px;color:var(--text3)}

/* 轮次主视觉 */
.hero{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:32px;padding:26px 28px 24px}
.hero-eyebrow{font-size:11.5px;font-weight:600;letter-spacing:.1em;text-transform:uppercase;
color:var(--text3);display:flex;align-items:center;gap:7px}
.hero-eyebrow::before{content:"";width:5px;height:5px;border-radius:50%;background:var(--blue)}
.hero-figure{display:flex;align-items:baseline;gap:10px;margin-top:6px}
.hero-num{font-size:clamp(62px,7.4vw,86px);font-weight:600;letter-spacing:-.045em;line-height:1.02;
font-variant-numeric:tabular-nums}
.hero-of{font-size:26px;color:#c7c7cc;font-weight:400}
.hero-total{font-size:26px;font-weight:500;color:var(--text3);letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.hero-note{font-size:12.5px;color:var(--text2);margin-top:2px}
.hero-track{height:5px;border-radius:999px;background:#eeeef1;margin-top:14px;overflow:hidden;max-width:320px}
.hero-track>i{display:block;height:5px;border-radius:999px;background:linear-gradient(90deg,#0a84ff,#0071e3)}
.hero-right{border-left:1px solid var(--hairline2);padding-left:32px;display:grid;
grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 20px;align-content:center}
.hero-meta{display:flex;flex-direction:column;gap:2px;min-width:0}
.hero-meta i{font-style:normal;font-size:11.5px;color:var(--text3)}
.hero-meta b{font-size:13.5px;font-weight:500;font-variant-numeric:tabular-nums;
white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.hero-meta b.mono{font-size:12.5px}

/* 指标块 */
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.kpi{background:var(--surface);border:1px solid var(--hairline);border-radius:var(--radius);
box-shadow:0 1px 1px rgba(0,0,0,.02),0 6px 18px -14px rgba(0,0,0,.2);padding:14px 16px 15px}
.kpi .k{font-size:12px;color:var(--text2);display:flex;align-items:center;gap:6px}
.kpi .v{font-size:27px;font-weight:600;letter-spacing:-.025em;margin-top:5px;line-height:1.15;
font-variant-numeric:tabular-nums}
.kpi .u{font-size:12px;font-weight:400;color:var(--text3);letter-spacing:0}

/* 布局 */
.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.grid2{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:16px}
@media (max-width:940px){
.hero{grid-template-columns:minmax(0,1fr);gap:22px}
.hero-right{border-left:none;padding-left:0;border-top:1px solid var(--hairline2);padding-top:20px}
.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
.grid3,.grid2{grid-template-columns:minmax(0,1fr)}}

.chart{display:block;width:100%;height:auto;overflow:visible}
.chart text{font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","PingFang SC",sans-serif}
.chart .pt{pointer-events:none}
.chart .guide{stroke:rgba(0,0,0,.14);stroke-width:1;shape-rendering:crispEdges}
.chart .hl-ring{fill:none;stroke-width:2}
.chart .hl-dot{stroke:#fff;stroke-width:1.5}

/* 悬停提示：与实时看板同一套样式 */
.chart-tip{position:fixed;z-index:60;pointer-events:none;display:none;
background:rgba(255,255,255,.98);border:1px solid rgba(0,0,0,.07);border-radius:12px;
padding:9px 12px 10px;min-width:142px;
box-shadow:0 12px 32px -14px rgba(0,0,0,.3),0 1px 2px rgba(0,0,0,.06);
font-size:12px;color:#1d1d1f}
.chart-tip .h{font-size:11px;color:#8e8e93;margin-bottom:6px;font-variant-numeric:tabular-nums}
.chart-tip .r{display:flex;align-items:baseline;gap:7px;line-height:1.75;white-space:nowrap}
.chart-tip .r i{width:7px;height:7px;border-radius:50%;flex:none;transform:translateY(-1px)}
.chart-tip .r .n{color:#6e6e73;flex:1}
.chart-tip .r b{font-weight:600;font-variant-numeric:tabular-nums}
.chart-tip .r em{font-style:normal;font-size:11px;color:#8e8e93;min-width:48px;text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:11.5px;color:var(--text2);margin-top:10px}
.legend i{display:inline-block;width:9px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}

/* 表格 */
table{border-collapse:collapse;width:100%;font-size:12.5px}
th,td{padding:7px 8px;border-bottom:1px solid var(--hairline2);text-align:right;white-space:nowrap;
font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--text3);font-weight:500;font-size:11.5px;border-bottom:1px solid var(--hairline)}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fafafc}
.barcell{width:34%;min-width:90px}
.bar{height:6px;border-radius:999px;background:#eeeef1;overflow:hidden}
.bar>i{display:block;height:6px;border-radius:999px;background:var(--blue)}

.mono{font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace}
.log{max-height:340px;overflow:auto;background:var(--soft);border:1px solid var(--hairline);
border-radius:var(--radius);padding:12px 14px;font-size:12px;line-height:1.72;color:#3a3a3c;
white-space:pre-wrap;word-break:break-all;
font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,"PingFang SC",monospace}
details summary{cursor:pointer;color:var(--text2);font-size:13px;outline:none;font-weight:500}
details summary::marker{color:var(--text3)}
details[open] summary{margin-bottom:12px}
.note{font-size:11.5px;color:var(--text3);border-top:1px solid var(--hairline2);padding-top:10px;margin-top:12px}
.sub{font-size:12.5px;color:var(--text2)}
.anom-card{background:#fdeeee;border-radius:var(--radius-lg);padding:16px 20px;display:flex;
flex-direction:column;gap:8px}
.anom{font-size:12.5px;line-height:1.55;color:#b3121f}
.anom::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;
background:currentColor;margin-right:8px;vertical-align:1.5px}
.footer{text-align:center;font-size:11.5px;color:var(--text3);line-height:1.7;padding:2px 0 4px}
@media (prefers-reduced-motion:reduce){*{transition:none !important}}
"""

TIP_JS = """
(function(){
  var tip = document.getElementById('chart-tip');
  if (!tip) return;
  var NS = 'http://www.w3.org/2000/svg';
  function fmtY(v){
    if (v === null || v === undefined || isNaN(v)) return '—';
    var n = Number(v);
    if (Math.abs(n) >= 1000) return n.toFixed(0);
    if (n !== 0 && Math.abs(n) < 0.001) return n.toExponential(2);
    return n.toFixed(3);
  }
  function fmtDelta(d){
    var a = Math.abs(d);
    return a > 0 && a < 0.001 ? a.toFixed(4) : a.toFixed(3);
  }
  function labelOf(data, x){
    if (data.kind === 'epoch') return 'epoch ' + Math.round(x);
    if (data.ipe > 0) return 'epoch ' + (Math.floor((x - 1) / data.ipe) + 1) + ' · iter ' + Math.round(x);
    return 'iter ' + Math.round(x);
  }
  document.querySelectorAll('script.chart-data').forEach(function(sc){
    var svg = sc.previousElementSibling;
    if (!svg || !svg.tagName || svg.tagName.toLowerCase() !== 'svg') return;
    var data;
    try { data = JSON.parse(sc.textContent); } catch (e) { return; }
    var series = data.s, pad = data.pad, xr = data.x, yr = data.y;
    var guide = document.createElementNS(NS, 'line');
    guide.setAttribute('class', 'guide');
    guide.style.display = 'none';
    svg.appendChild(guide);
    var rings = [], dots = [];
    series.forEach(function(s){
      var a = document.createElementNS(NS, 'circle');
      a.setAttribute('class', 'hl-ring'); a.setAttribute('stroke', s.c); a.style.display = 'none';
      svg.appendChild(a); rings.push(a);
      var b = document.createElementNS(NS, 'circle');
      b.setAttribute('class', 'hl-dot'); b.setAttribute('fill', s.c); b.style.display = 'none';
      svg.appendChild(b); dots.push(b);
    });
    function pxOf(x){ return pad[0] + (x - xr[0]) / (xr[1] - xr[0]) * pad[2]; }
    function pyOf(y){ return pad[1] + (1 - (y - yr[0]) / (yr[1] - yr[0])) * pad[3]; }
    function nearest(pts, x){
      var n = pts.length;
      if (!n) return -1;
      if (x <= pts[0][0]) return 0;
      if (x >= pts[n - 1][0]) return n - 1;
      var lo = 0, hi = n - 1;
      while (lo < hi) { var mid = (lo + hi) >> 1; if (pts[mid][0] < x) lo = mid + 1; else hi = mid; }
      var b = pts[lo], a = pts[Math.max(0, lo - 1)];
      return (x - a[0] <= b[0] - x) ? Math.max(0, lo - 1) : lo;
    }
    function clear(){
      guide.style.display = 'none';
      rings.forEach(function(c){ c.style.display = 'none'; });
      dots.forEach(function(c){ c.style.display = 'none'; });
      tip.style.display = 'none';
    }
    svg.addEventListener('mousemove', function(ev){
      var m = svg.getScreenCTM();
      if (!m) return;
      var p = svg.createSVGPoint();
      p.x = ev.clientX; p.y = ev.clientY;
      var q = p.matrixTransform(m.inverse());
      var tol = Math.max(pad[2] / 60, 6);
      /* 鼠标是 viewBox 像素，二分要找的是数据 x */
      var dataX = xr[0] + (q.x - pad[0]) / pad[2] * (xr[1] - xr[0]);
      var best = null;
      series.forEach(function(s){
        var i = nearest(s.p, dataX);
        if (i < 0) return;
        var d = Math.abs(pxOf(s.p[i][0]) - q.x);
        if (!best || d < best.d) best = { d: d, x: s.p[i][0] };
      });
      if (!best || best.d > tol) { clear(); return; }
      var hx = best.x, rows = [];
      series.forEach(function(s, si){
        var i = nearest(s.p, hx);
        if (i < 0) return;
        if (Math.abs(pxOf(s.p[i][0]) - pxOf(hx)) > tol) return;
        rows.push({ s: s, pt: s.p[i], prev: i > 0 ? s.p[i - 1] : null, si: si });
      });
      if (!rows.length) { clear(); return; }
      series.forEach(function(s, si){
        var hit = rows.filter(function(r){ return r.si === si; })[0];
        if (!hit) { rings[si].style.display = 'none'; dots[si].style.display = 'none'; return; }
        var cx = pxOf(hit.pt[0]), cy = pyOf(hit.pt[1]);
        rings[si].setAttribute('cx', cx); rings[si].setAttribute('cy', cy);
        rings[si].setAttribute('r', 7.5); rings[si].style.display = '';
        dots[si].setAttribute('cx', cx); dots[si].setAttribute('cy', cy);
        dots[si].setAttribute('r', 4); dots[si].style.display = '';
      });
      var gx = pxOf(hx);
      guide.setAttribute('x1', gx); guide.setAttribute('x2', gx);
      guide.setAttribute('y1', pad[1]); guide.setAttribute('y2', pad[1] + pad[3]);
      guide.style.display = '';
      var htmlStr = '<div class="h">' + labelOf(data, hx) + '</div>';
      rows.forEach(function(r){
        var d = r.prev ? (r.pt[1] - r.prev[1]) : null;
        var delta = (d === null || isNaN(d) || d === 0) ? ''
          : '<em>' + (d > 0 ? '▲ ' : '▼ ') + fmtDelta(d) + '</em>';
        htmlStr += '<div class="r"><i style="background:' + r.s.c + '"></i>' +
          '<span class="n">' + r.s.n + '</span><b>' + fmtY(r.pt[1]) + '</b>' + delta + '</div>';
      });
      tip.innerHTML = htmlStr;
      tip.style.display = 'block';
      var gap = 14, x = ev.clientX + gap, y = ev.clientY - tip.offsetHeight - gap;
      if (x + tip.offsetWidth > window.innerWidth - 8) x = ev.clientX - tip.offsetWidth - gap;
      if (y < 8) y = ev.clientY + gap;
      tip.style.left = Math.max(8, x) + 'px';
      tip.style.top = y + 'px';
    });
    svg.addEventListener('mouseleave', clear);
  });
})();
"""


# ------------------------------------------------------------------ 读数据
def _read_jsonl(path):
    records = []
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _fmt(v, dec=3):
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f != f or f in (float("inf"), float("-inf")):
        return "—"
    if abs(f) >= 1000:
        return f"{f:,.0f}"
    if f != 0 and abs(f) < 0.001:
        return f"{f:.2e}"
    return f"{f:.{dec}f}"


def _fmt_dur(sec):
    if sec is None:
        return "—"
    sec = max(0, float(sec))
    h, m, s = int(sec // 3600), int(sec % 3600 // 60), int(sec % 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


# ------------------------------------------------------------------ SVG 图
def _mark_indexes(points, plot_width=600):
    """数据点标记的抽样：点间距 >= 6px 时全标；太密才抽样，并始终保留首尾与拐点。

    与实时看板 canvas 的 `pickMarkIdx` 完全同一套规则，两处图表观感一致。
    """
    n = len(points)
    spacing = 16  # 标记之间至少留 16px，否则白色描边会互相压住、糊成一条带
    if n <= max(8, int(plot_width // spacing)):
        return list(range(n))
    keep = {0, n - 1}
    step = max(2, math.ceil(n * spacing / plot_width))
    keep.update(range(step, n - 1, step))
    turns = 0
    for i in range(1, n - 1):
        if turns >= 12:
            break
        a, b, c = points[i - 1][1], points[i][1], points[i + 1][1]
        if (b - a) * (c - b) < 0:
            keep.add(i)
            turns += 1
    return sorted(keep)


def _lttb(points, threshold):
    """LTTB 降采样（与看板 canvas 同一算法）：保留尖峰与拐点，纯抽样会削峰。"""
    n = len(points)
    if threshold >= n or threshold < 3:
        return points
    out = [points[0]]
    bucket = (n - 2) / (threshold - 2)
    a = 0
    for i in range(threshold - 2):
        s0 = int((i + 1) * bucket) + 1
        s1 = min(int((i + 2) * bucket) + 1, n)
        seg = points[s0:s1] or [points[min(s0, n - 1)]]
        ax = sum(p[0] for p in seg) / len(seg)
        ay = sum(p[1] for p in seg) / len(seg)
        f0 = int(i * bucket) + 1
        f1 = min(int((i + 1) * bucket) + 1, n)
        best, idx = -1.0, f0
        for j in range(f0, f1):
            area = abs(
                (points[a][0] - ax) * (points[j][1] - points[a][1])
                - (points[a][0] - points[j][0]) * (ay - points[a][1])
            )
            if area > best:
                best, idx = area, j
        out.append(points[idx])
        a = idx
    out.append(points[n - 1])
    return out


def _nice_step(span, max_ticks):
    """1/2/5×10^k 的整步长。"""
    raw = span / max(1, max_ticks)
    if raw <= 0:
        return 1
    mag = 10 ** math.floor(math.log10(raw))
    norm = raw / mag
    step = (1 if norm <= 1 else 2 if norm <= 2 else 5 if norm <= 5 else 10) * mag
    return max(1, int(round(step)))


def _x_ticks(x0, x1, plot_width):
    """按可用宽度决定刻度个数，并保证右端有值，避免"看不到终点"。"""
    max_ticks = max(3, min(8, int(plot_width // 64)))
    step = _nice_step(x1 - x0, max_ticks)
    ticks = []
    v = math.ceil(x0 / step) * step
    while v <= x1 - step * 0.4:
        ticks.append(v)
        v += step
    ticks.append(x1)          # 末端永远有标签，范围不被截断
    if len(ticks) < 2:
        ticks.insert(0, x0)
    return ticks


def _tick_layout(ticks, to_px, pad_l, pad_r, width, is_epoch):
    """把刻度值排成不重叠的文字位置：按估算字宽跳过挤不下的，末尾刻度优先保留。"""
    placed = []
    last_right = None
    for v in ticks:
        label = _fmt_tick(v, is_epoch)
        w = max(14.0, len(label) * 6.2)
        px = to_px(v)
        anchor, left = "middle", px - w / 2
        if px - pad_l < w / 2 + 2:
            anchor, left = "start", pad_l
        elif width - pad_r - px < w / 2 + 2:
            anchor, left = "end", width - pad_r - w
        if last_right is not None and left < last_right + 8:
            if v is ticks[-1] and placed:      # 末尾刻度优先级最高：挤掉前一个
                placed.pop()
                placed.append((px, label, anchor))
            continue
        placed.append((px, label, anchor))
        last_right = left + w
    return placed


def _fmt_tick(v, is_epoch):
    if is_epoch:
        return str(int(round(v)))
    if v >= 10000:
        return f"{v / 1000:.0f}k"
    if v >= 1000:
        return f"{v / 1000:.1f}".replace(".0", "") + "k"
    return str(int(round(v)))


def _svg_chart(
    series,
    width=520,
    height=170,
    y_from0=False,
    x_label="iter",
    dec=2,
    empty="无数据",
    fill=False,
    ipe=None,
):
    """series: [(name, color, [(x, y), ...])]，返回内联 SVG 字符串 + 悬停数据。

    - fill=True 时给第一条曲线加一层自上而下淡出的面积渐变（只用于单曲线图）；
    - 返回的 HTML 末尾附一段 `<script type="application/json" class="chart-data">`，
      由页面底部的内联 JS 读取，实现悬停提示（无外部依赖）。
    """
    pad_l, pad_r, pad_t, pad_b = 50, 12, 14, 26
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    pts_all = [(x, y) for _, _, pts in series for x, y in pts if y is not None]
    if not pts_all:
        return (
            f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">'
            f'<text x="{pad_l}" y="{height / 2}" font-size="12" fill="#a1a1a6">{html.escape(empty)}</text></svg>'
        )

    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1
    if y_from0:
        y0 = min(0.0, y0)
    if y1 == y0:
        y1 = y0 + (abs(y0) * 0.1 or 1.0)
    y_min_data = y0
    span = y1 - y0
    y0 -= span * 0.06
    y1 += span * 0.08
    if y_min_data >= 0 and y0 < 0:
        y0 = 0.0  # 非负指标不要出现负刻度
    # 数据几乎没变化时把 y 轴撑到 2%，否则 0.01 的抖动会被放大成一条悬崖
    min_span = max(abs(y0), abs(y1)) * 0.02
    if y1 - y0 < min_span:
        mid = (y0 + y1) / 2
        y0, y1 = mid - min_span / 2, mid + min_span / 2
    if y_from0:
        y0 = max(0.0, y0)

    def X(v):
        return pad_l + (v - x0) / (x1 - x0) * pw

    def Y(v):
        return pad_t + (1 - (v - y0) / (y1 - y0)) * ph

    dec = 3 if (y1 - y0) < 1 else dec
    defs = []
    body = []
    for i in range(4):
        yv = y0 + (y1 - y0) * i / 3
        py = Y(yv)
        body.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" stroke="#f0f0f3" stroke-width="1"/>'
        )
        body.append(f'<text x="4" y="{py + 3.5:.1f}" font-size="10.5" fill="#a1a1a6">{_fmt(yv, dec)}</text>')
    is_epoch = x_label == "epoch"
    # 自适应 x 刻度：个数随宽度变，首尾改对齐方式，挤不下的自动跳过（末尾优先）
    for px, label, anchor in _tick_layout(
        _x_ticks(x0, x1, pw), X, pad_l, pad_r, width, is_epoch
    ):
        body.append(
            f'<text x="{px:.1f}" y="{height - 6}" font-size="10.5" fill="#a1a1a6" '
            f'text-anchor="{anchor}">{label}</text>'
        )

    payload = {
        "x": [round(float(x0), 4), round(float(x1), 4)],
        "y": [round(float(y0), 4), round(float(y1), 4)],
        "pad": [pad_l, pad_t, pw, ph],
        "kind": "epoch" if is_epoch else "iter",
        "ipe": int(ipe or 0),
        "s": [],
    }

    for name, color, pts in series:
        pts = [(float(x), float(y)) for x, y in pts if y is not None]
        if not pts:
            continue

        # 线本身用 LTTB 降采样（每像素约 2 点），尖峰/拐点保留；标记与悬停仍用全量点
        dense = _lttb(pts, max(160, int(pw * 2)))

        if fill and len(dense) > 1:
            gid = f"g{next(_grad_seq)}"
            defs.append(
                f'<linearGradient id="{gid}" x1="0" y1="0" x2="0" y2="1">'
                f'<stop offset="0" stop-color="{color}" stop-opacity="0.16"/>'
                f'<stop offset="1" stop-color="{color}" stop-opacity="0"/>'
                "</linearGradient>"
            )
            d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in dense)
            body.append(
                f'<polygon points="{X(dense[0][0]):.1f},{pad_t + ph:.1f} {d} '
                f'{X(dense[-1][0]):.1f},{pad_t + ph:.1f}" fill="url(#{gid})" stroke="none"/>'
            )

        if len(dense) > 1:
            d = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in dense)
            body.append(
                f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" stroke-linecap="round"/>'
            )

        # 实际数据点标记：点多时抽样，但保留首尾与拐点，避免密集点糊成一片
        for i in _mark_indexes(pts, pw):
            x, y = pts[i]
            body.append(
                f'<circle class="pt" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" '
                f'fill="{color}" stroke="#fff" stroke-width="1.5"/>'
            )

        # 悬停数据：只存 [x, y]，轮次标签/变化量/像素坐标由前端按线性映射即时算出
        payload["s"].append(
            {"n": name, "c": color, "p": [[round(x, 3), round(y, 4)] for x, y in pts]}
        )

    out = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img">']
    if defs:
        out.append("<defs>" + "".join(defs) + "</defs>")
    out.extend(body)
    out.append("</svg>")
    if payload["s"]:
        blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        out.append(f'<script type="application/json" class="chart-data">{blob}</script>')
    return "".join(out)


def _legend(items):
    spans = "".join(
        f'<span><i style="background:{c}"></i>{html.escape(n)}</span>' for n, c, _ in items
    )
    return f'<div class="legend">{spans}</div>'


# ------------------------------------------------------------------ 页面块
def _kpi(label, value, unit=""):
    u = f' <span class="u">{html.escape(unit)}</span>' if unit else ""
    return f'<div class="kpi"><div class="k">{html.escape(label)}</div><div class="v">{value}{u}</div></div>'


def _hero_meta(label, value, mono=False):
    cls = ' class="mono"' if mono else ""
    return (
        f'<div class="hero-meta"><i>{html.escape(label)}</i>'
        f"<b{cls}>{html.escape(str(value if value is not None and value != '' else '—'))}</b></div>"
    )


def _per_class_table(evals, class_names=None):
    if not evals:
        return '<p class="sub">本次训练没有完成任何验证（可能没到 eval_interval 就结束了）。</p>'
    ev = evals[-1]
    per = ev.get("per_class") or {}
    rows = []
    for name, item in per.items():
        ap50 = item.get("AP50")
        ap = item.get("AP")
        n_gt = item.get("num_gt", 0)
        pct = 0.0 if ap50 is None else max(0.0, min(1.0, float(ap50))) * 100
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(name))}</td>"
            f"<td>{n_gt}</td>"
            f'<td>{_fmt(ap50)}</td>'
            f'<td class="barcell"><div class="bar"><i style="width:{pct:.1f}%"></i></div></td>'
            f"<td>{_fmt(ap)}</td>"
            "</tr>"
        )
    if not rows:
        return '<p class="sub">该次评估没有类别明细。</p>'
    head = (
        "<thead><tr><th>类别</th><th>GT 框数</th><th>AP@0.5</th><th></th><th>AP@0.5:0.95</th></tr></thead>"
    )
    return f'<table>{head}<tbody>{"".join(rows)}</tbody></table>'


def _epoch_table(epochs):
    if not epochs:
        return '<p class="sub">无记录。</p>'
    rows = []
    for e in epochs[-15:]:
        rows.append(
            "<tr>"
            f"<td>{e.get('epoch')}</td>"
            f"<td>{_fmt(e.get('avg_loss'), 4)}</td>"
            f"<td>{_fmt(e.get('duration_sec'), 1)}</td>"
            f"<td>{_fmt(e.get('lr'), 8)}</td>"
            "</tr>"
        )
    head = "<thead><tr><th>epoch</th><th>平均 loss</th><th>耗时 (s)</th><th>lr</th></tr></thead>"
    more = f'<div class="note">仅显示最后 15 轮，共 {len(epochs)} 轮。</div>' if len(epochs) > 15 else ""
    return f'<table>{head}<tbody>{"".join(rows)}</tbody></table>{more}'


def _eval_table(evals):
    if not evals:
        return '<p class="sub">无验证记录。</p>'
    rows = []
    for e in evals:
        mark = " ·" if e.get("is_best") else ""
        rows.append(
            "<tr>"
            f"<td>{e.get('epoch')}{mark}</td>"
            f"<td>{_fmt(e.get('mAP50'), 4)}</td>"
            f"<td>{_fmt(e.get('mAP50_95'), 4)}</td>"
            f"<td>{_fmt(e.get('precision'), 3)}</td>"
            f"<td>{_fmt(e.get('recall'), 3)}</td>"
            "</tr>"
        )
    head = (
        "<thead><tr><th>epoch</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th><th>P</th><th>R</th></tr></thead>"
    )
    return f'<table>{head}<tbody>{"".join(rows)}</tbody></table>'


def _meta_table(meta, state_rec, workdir):
    items = [
        ("实验名", meta.get("exp_name") or workdir.name),
        ("设备", meta.get("device")),
        ("类别数", meta.get("num_classes")),
        ("计划轮数", meta.get("epochs")),
        ("每轮迭代", meta.get("iters_per_epoch")),
        ("batch", meta.get("batch_size")),
        ("尺寸模式", meta.get("size_mode")),
        ("PyTorch", meta.get("torch")),
        ("续训自", meta.get("resume_from")),
        ("结束状态", state_rec.get("state")),
    ]
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v if v is not None else '—'))}</td></tr>"
        for k, v in items
    )
    return f'<table><tbody>{rows}</tbody></table>'


# ------------------------------------------------------------------ 主流程
def build_static_report(workdir, out_name=REPORT_NAME, log_lines=200, class_names=None):
    """把 `workdir` 下的训练产物渲染成一个单文件 HTML，返回路径。"""
    workdir = Path(workdir)
    records = _read_jsonl(workdir / "metrics.jsonl")

    # 同名实验可能被重跑多次（每次都从头写 metrics.jsonl 之外，旧版还会追加）：
    # 以「最后一次全新训练」的 meta 为起点，避免把两轮训练的曲线连成一条假折线。
    # 续训的 meta 带 resume_from，不会命中这里，所以续训仍能看到完整历史。
    start = next(
        (i for i in range(len(records) - 1, -1, -1)
         if records[i].get("type") == "meta" and not records[i].get("resume_from")),
        None,
    )
    if start is not None:
        records = records[start:]

    metas = [r for r in records if r.get("type") == "meta"]
    states = [r for r in records if r.get("type") == "state"]
    iters = [r for r in records if r.get("type") == "iter"]
    epochs = [r for r in records if r.get("type") == "epoch"]
    evals = [r for r in records if r.get("type") == "eval"]

    meta = metas[-1] if metas else {}
    state_rec = states[-1] if states else {}
    state = state_rec.get("state", "unknown")
    cls = state if state in ("running", "finished", "failed", "killed") else "unknown"

    # 概览
    best_eval = max(evals, key=lambda e: (e.get("mAP50_95") or -1), default=None)
    last_iter = iters[-1] if iters else {}

    total_iters = int(meta.get("total_iters") or 0)
    if meta.get("max_iters"):
        total_iters = min(total_iters, int(meta["max_iters"]))

    # 训练耗时 = 各轮耗时之和 + 各次评估耗时（续训多段也能累加；不含中间闲置时间）
    active_sec = None
    if epochs:
        active_sec = sum(float(e.get("duration_sec") or 0) for e in epochs) + sum(
            float(e.get("seconds") or 0) for e in evals
        )

    # 曲线
    loss_series = [("total", COLORS["total"], [(r["global_iter"], (r.get("loss") or {}).get("total")) for r in iters])]
    part_series = [
        ("iou", COLORS["iou"], [(r["global_iter"], (r.get("loss") or {}).get("iou")) for r in iters]),
        ("obj", COLORS["obj"], [(r["global_iter"], (r.get("loss") or {}).get("obj")) for r in iters]),
        ("cls", COLORS["cls"], [(r["global_iter"], (r.get("loss") or {}).get("cls")) for r in iters]),
    ]
    map_series = [
        ("mAP@0.5", COLORS["map50"], [(e["epoch"], e.get("mAP50")) for e in evals]),
        ("mAP@0.5:0.95", COLORS["map"], [(e["epoch"], e.get("mAP50_95")) for e in evals]),
    ]

    # 悬停提示的「第几轮」由前端按 iters_per_epoch 反推，无需为每个点存标签
    ipe = int((meta or {}).get("iters_per_epoch") or 0)

    last_epoch_rec = epochs[-1] if epochs else {}
    final_epoch = last_epoch_rec.get("epoch") or last_iter.get("epoch") or 0
    planned_epochs = int(meta.get("epochs") or 0)
    done_iters = last_iter.get("global_iter")

    kpis = "".join(
        [
            _kpi("最佳 mAP@0.5", _fmt(best_eval.get("mAP50") if best_eval else None)),
            _kpi("最佳 mAP@0.5:0.95", _fmt(best_eval.get("mAP50_95") if best_eval else None)),
            _kpi(
                "最佳轮次",
                _fmt(best_eval.get("epoch"), 0) if best_eval else "—",
                "epoch" if best_eval else "",
            ),
            _kpi("最终训练损失", _fmt((last_iter.get("loss") or {}).get("total"))),
        ]
    )

    # 日志
    log_path = workdir / "train.log"
    log_text = ""
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        log_text = "\n".join(lines[-log_lines:])

    anomalies = []
    if state == "failed":
        err = (state_rec.get("error") or "").strip().splitlines()
        anomalies.append("训练失败：" + (err[-1] if err else "见日志"))
    elif state == "killed":
        anomalies.append("训练被中断（Ctrl+C 或强杀），last_ckpt 可用于 --resume 续训。")
    elif state == "dead":
        anomalies.append("训练进程已消失，但状态仍为 running。")
    if not evals and iters:
        anomalies.append("本次训练没有产生验证结果（未到 eval_interval 或提前结束）。")

    anom_html = "".join(f'<div class="anom">{html.escape(a)}</div>' for a in anomalies)
    gen_time = time.strftime("%Y-%m-%d %H:%M:%S")

    if planned_epochs:
        note = f"计划 {_fmt(planned_epochs, 0)} 轮"
        if meta.get("iters_per_epoch"):
            note += f" · 每轮 {meta['iters_per_epoch']} 迭代"
    else:
        note = "轮次信息未上报"
    ep_pct = min(100.0, final_epoch / planned_epochs * 100) if planned_epochs else 0.0
    exp_title = html.escape(str(meta.get("exp_name") or workdir.name))

    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="color-scheme" content="light">',
        f"<title>训练看板 · {exp_title}</title>",
        f"<style>{CSS}</style></head><body><div class='wrap'>",
    ]

    # 顶栏（品牌 + 生成时间 + 状态）
    parts.append(
        "<div class='topbar'>"
        "<div class='brand'>"
        "<div class='brand-mark' aria-hidden='true'>"
        '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="#fff" '
        'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 16.5l4.6-5.2 3.4 2.5L20 5.6"/></svg></div>'
        "<div>"
        "<div class='brand-title'>训练看板</div>"
        f"<div class='brand-sub'>{exp_title}</div>"
        "</div></div>"
        "<div class='topbar-right'>"
        f"<span class='stamp'>生成于 {gen_time}</span>"
        f"<span class='badge s-{cls}'>{html.escape(state)}</span>"
        "</div></div>"
    )

    # 轮次主视觉：整页最大的数字，放在第一屏左上
    hero_meta = "".join(
        [
            _hero_meta("实验名", meta.get("exp_name") or workdir.name),
            _hero_meta("结束状态", state),
            _hero_meta("完成迭代", f"{_fmt(done_iters, 0)} / {total_iters or '?'}"),
            _hero_meta("训练耗时", _fmt_dur(active_sec)),
        ]
    )
    parts.append(
        "<div class='card hero'>"
        "<div>"
        "<div class='hero-eyebrow'>训练轮次 · Epoch</div>"
        "<div class='hero-figure'>"
        f"<span class='hero-num'>{_fmt(final_epoch, 0) if final_epoch else '—'}</span>"
        "<span class='hero-of'>/</span>"
        f"<span class='hero-total'>{_fmt(planned_epochs, 0) if planned_epochs else '?'}</span>"
        "</div>"
        f"<div class='hero-note'>{note}</div>"
        f"<div class='hero-track'><i style='width:{ep_pct:.1f}%'></i></div>"
        "</div>"
        f"<div class='hero-right'>{hero_meta}</div>"
        "</div>"
    )

    if anom_html:
        parts.append(f"<div class='anom-card'>{anom_html}</div>")

    parts.append(f"<div class='kpis'>{kpis}</div>")

    # 曲线
    parts.append(
        "<div class='card'>"
        "<div class='card-head'><span class='card-title'>训练损失 total</span>"
        f"<span class='card-note'>按 iter · {len(iters)} 个点</span></div>"
        f"{_svg_chart(loss_series, width=1040, height=230, x_label='iter', fill=True, ipe=ipe)}"
        f"{_legend(loss_series)}"
        "</div>"
    )
    parts.append(
        "<div class='grid3'>"
        "<div class='card'><div class='card-head'><span class='card-title'>iou 损失</span></div>"
        f"{_svg_chart(part_series[:1], width=330, height=165, x_label='iter', fill=True, ipe=ipe)}</div>"
        "<div class='card'><div class='card-head'><span class='card-title'>obj 损失</span></div>"
        f"{_svg_chart(part_series[1:2], width=330, height=165, x_label='iter', fill=True, ipe=ipe)}</div>"
        "<div class='card'><div class='card-head'><span class='card-title'>cls 损失</span></div>"
        f"{_svg_chart(part_series[2:], width=330, height=165, x_label='iter', fill=True, ipe=ipe)}</div>"
        "</div>"
    )
    parts.append(
        "<div class='grid2'>"
        "<div class='card'>"
        "<div class='card-head'><span class='card-title'>验证 mAP</span>"
        "<span class='card-note'>按 epoch</span></div>"
        f"{_svg_chart(map_series, width=660, height=220, y_from0=True, x_label='epoch')}"
        f"{_legend(map_series)}</div>"
        "<div class='card'><div class='card-head'><span class='card-title'>训练配置</span></div>"
        f"{_meta_table(meta, state_rec, workdir)}</div>"
        "</div>"
    )

    # 表
    parts.append(
        "<div class='grid2'>"
        "<div class='card'><div class='card-head'><span class='card-title'>每类 AP</span>"
        "<span class='card-note'>最后一次验证</span></div>"
        f"{_per_class_table(evals, class_names)}</div>"
        "<div class='card'><div class='card-head'><span class='card-title'>验证记录</span></div>"
        f"{_eval_table(evals)}</div>"
        "</div>"
    )
    parts.append(
        "<div class='card'><div class='card-head'><span class='card-title'>每轮耗时与平均损失</span>"
        f"<span class='card-note'>共 {len(epochs)} 轮</span></div>{_epoch_table(epochs)}</div>"
    )

    # 日志
    if log_text:
        n_log = len(log_text.splitlines())
        parts.append(
            "<div class='card'><details><summary>"
            f"运行日志（最后 {n_log} 行，点击展开）</summary>"
            f"<div class='log'>{html.escape(log_text)}</div></details></div>"
        )

    parts.append(
        "<div class='footer'>"
        "由 scripts/make_report.py 生成的单文件看板 · 数据源 workdirs/&lt;exp&gt;/metrics.jsonl 与 train.log"
        f"<br>目录 {html.escape(str(workdir))} · 共 {len(iters)} 个指标点 / {len(epochs)} 轮 / {len(evals)} 次验证"
        "</div></div>"
        "<div id='chart-tip' class='chart-tip'></div>"
        f"<script>{TIP_JS}</script>"
        "</body></html>"
    )

    out = workdir / out_name
    out.write_text("".join(parts), encoding="utf-8")
    return out
