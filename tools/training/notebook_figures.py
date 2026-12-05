"""Draw the training notebook's small quantitative figures."""

from html import escape

import numpy as np

from ..notebook_display import NotebookSVG


COLORS = ("#175779", "#bd542e", "#56723a")


def lines(title, series, *, xlabel, ylabel, zero=False):
    """Plot named numeric (x, y) samples on a shared linear scale in an inline SVG."""
    left, right, top, bottom = 78, 718, 55, 252
    xvalues = np.concatenate([x for x, _ in series.values()])
    yvalues = np.concatenate([y for _, y in series.values()])
    xmin, xmax = xvalues.min(), xvalues.max()
    ymin, ymax = yvalues.min(), yvalues.max()
    if zero:
        ymin = min(0, ymin)
    pad = (ymax - ymin) * .04
    ymin, ymax = ymin - pad, ymax + pad

    def xcoord(x):
        return left + (x - xmin) / (xmax - xmin) * (right - left)

    def ycoord(y):
        return bottom - (y - ymin) / (ymax - ymin) * (bottom - top)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 335" width="750" '
             f'role="img" style="max-width:100%;background:white;font:14px sans-serif;fill:#172b36">'
             f'<title>{escape(title)}</title><text x="18" y="24" font-size="18" font-weight="bold">{escape(title)}</text>'
             f'<text x="{left}" y="44" font-size="13">{escape(ylabel)}</text>']
    for y in np.linspace(ymin + pad, ymax - pad, 5):
        yy = ycoord(y)
        parts.append(f'<path d="M{left},{yy}H{right}" stroke="#dce4e7"/>'
                     f'<text x="{left-10}" y="{yy+4}" text-anchor="end">{y:.3g}</text>')
    for x in np.linspace(xmin, xmax, 6):
        xx = xcoord(x)
        parts.append(f'<text x="{xx}" y="{bottom+20}" text-anchor="middle">{x:,.0f}</text>')
    parts.append(f'<path d="M{left},{top}V{bottom}H{right}" fill="none" stroke="#80939c"/>'
                 f'<text x="{(left+right)//2}" y="295" text-anchor="middle">{escape(xlabel)}</text>')
    for i, (label, (xx, yy)) in enumerate(series.items()):
        color = COLORS[i % len(COLORS)]
        points = " ".join(f"{xcoord(x):.2f},{ycoord(y):.2f}" for x, y in zip(xx, yy, strict=True))
        legend_x = left + i * 213
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.8"/>'
                     f'<path d="M{legend_x},318h22" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{legend_x+28}" y="323">{escape(label)}</text>')
    return NotebookSVG("".join(parts) + "</svg>")


def validation_differences(labels, differences):
    """Draw signed paired utility differences in percentage points, centered at zero."""
    extent = max(abs(value) for value in differences)
    center, half = 340, 225
    height = 80 + 30 * len(labels)
    title = "移除參考原型直接分數後，各驗證盤組的效用變化"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 690 {height}" width="690" '
             f'role="img" style="max-width:100%;background:white;font:14px sans-serif;fill:#172b36">'
             f'<title>{title}</title><text x="16" y="25" font-weight="bold" font-size="18">{title}</text>'
             f'<text x="{center}" y="50" text-anchor="middle">0</text>'
             f'<path d="M{center},55V{height-15}" stroke="#758c99"/>'
             '<text x="675" y="50" text-anchor="end">差值（百分點）</text>']
    for i, (label, difference) in enumerate(zip(labels, differences, strict=True)):
        width = half * abs(difference) / extent
        y = 62 + 30 * i
        x = center if difference >= 0 else center - width
        fill = COLORS[0] if difference >= 0 else COLORS[1]
        parts.append(f'<text x="15" y="{y+13}">{escape(label)}</text>'
                     f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="16" fill="{fill}"/>'
                     f'<text x="671" y="{y+13}" text-anchor="end">{difference:+.3f}</text>')
    return NotebookSVG("".join(parts) + "</svg>")
