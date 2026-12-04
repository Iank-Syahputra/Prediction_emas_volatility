"""Small server-rendered SVG charts.

The application intentionally avoids external chart libraries so the dashboard
works offline and remains easy to audit. Every chart is plain SVG generated from
artifacts that have already been validated.
"""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Any

from markupsafe import Markup

MONTHS_SHORT = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
]


def _as_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    if hasattr(value, "date"):
        return value.date()
    return date.fromisoformat(str(value)[:10])


def _format_date(value: Any) -> str:
    parsed = _as_date(value)
    return f"{parsed.day} {MONTHS_SHORT[parsed.month - 1]}"


def _format_number(value: float, decimals: int, suffix: str, prefix: str) -> str:
    text = f"{value:,.{decimals}f}"
    text = text.replace(",", "\u00a0").replace(".", ",").replace("\u00a0", ".")
    return f"{prefix}{text}{suffix}"


def line_chart(
    points: list[dict[str, Any]],
    series: list[dict[str, Any]],
    *,
    width: int = 760,
    height: int = 240,
    y_suffix: str = "",
    y_prefix: str = "",
    y_decimals: int = 2,
    y_zero: bool = False,
    aria_label: str = "Grafik garis",
) -> Markup:
    """Render one or more series as a responsive SVG line chart.

    ``series`` items use the shape::

        {"key": "vol_20_pct", "label": "Volatilitas", "color": "#2f6f8f", "area": True}
    """
    if not points or not series:
        return Markup("")

    valid = [
        point for point in points
        if all(point.get(item["key"]) is not None for item in series)
    ]
    if len(valid) < 2:
        return Markup("")

    all_values = [
        float(point[item["key"]])
        for point in valid
        for item in series
    ]
    low = min(all_values)
    high = max(all_values)
    if y_zero:
        low = min(0.0, low)
    if high <= low:
        high = low + 1.0

    padding = (high - low) * 0.09
    low -= padding
    high += padding
    if y_zero and low < 0:
        low = 0.0

    left, right, top, bottom = 62, width - 18, 18, height - 36
    plot_width = max(right - left, 1)
    plot_height = max(bottom - top, 1)
    count = len(valid)

    def x_position(index: int) -> float:
        if count == 1:
            return left + plot_width / 2
        return left + plot_width * index / (count - 1)

    def y_position(value: float) -> float:
        return top + (high - value) / (high - low) * plot_height

    svg_parts: list[str] = [
        (
            f'<svg class="chart-svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{escape(aria_label)}" '
            f'xmlns="http://www.w3.org/2000/svg">'
        ),
        f"<title>{escape(aria_label)}</title>",
    ]

    tick_count = 4
    for index in range(tick_count):
        value = low + (high - low) * index / (tick_count - 1)
        y = y_position(value)
        svg_parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
            f'stroke="#e4ded2" stroke-width="1" />'
        )
        svg_parts.append(
            f'<text x="{left - 9}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#718096" font-size="10">'
            f"{escape(_format_number(value, y_decimals, y_suffix, y_prefix))}</text>"
        )

    label_indexes = sorted({0, count // 2, count - 1})
    for index in label_indexes:
        x = x_position(index)
        anchor = "start" if index == 0 else "end" if index == count - 1 else "middle"
        svg_parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" '
            f'stroke="#eee9df" stroke-width="1" />'
        )
        svg_parts.append(
            f'<text x="{x:.1f}" y="{height - 13}" text-anchor="{anchor}" '
            f'fill="#718096" font-size="10">'
            f"{escape(_format_date(valid[index]['date']))}</text>"
        )

    for item in series:
        color = escape(str(item["color"]))
        coordinates = [
            (x_position(index), y_position(float(point[item["key"]])))
            for index, point in enumerate(valid)
        ]
        point_string = " ".join(f"{x:.1f},{y:.1f}" for x, y in coordinates)

        if item.get("area"):
            area_points = (
                f"{coordinates[0][0]:.1f},{bottom:.1f} "
                + point_string
                + f" {coordinates[-1][0]:.1f},{bottom:.1f}"
            )
            svg_parts.append(
                f'<polygon points="{area_points}" fill="{color}" opacity="0.09" />'
            )

        dash = ' stroke-dasharray="5 4"' if item.get("dash") else ""
        svg_parts.append(
            f'<polyline points="{point_string}" fill="none" stroke="{color}" '
            f'stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" '
            f'vector-effect="non-scaling-stroke"{dash} />'
        )
        last_x, last_y = coordinates[-1]
        svg_parts.append(
            f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="3.4" '
            f'fill="{color}" stroke="#fffdf8" stroke-width="1.5" />'
        )

    svg_parts.append("</svg>")
    return Markup("".join(svg_parts))
