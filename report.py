from __future__ import annotations


# ── Table ───────────────────────────────────────────────────────────────────

def table(rows: list[tuple], headers: list[str], col_width: int = 14) -> str:
    """Render a fixed-width ASCII table."""
    sep = "+" + (("-" * col_width + "+") * len(headers))
    fmt = "|" + ("".join(f"{{:^{col_width}}}|" for _ in headers))
    lines = [sep, fmt.format(*headers), sep]
    for row in rows:
        lines.append(fmt.format(*[str(v) for v in row]))
    lines.append(sep)
    return "\n".join(lines)


# ── Bar chart ───────────────────────────────────────────────────────────────

def bar_chart(
    values: list[float],
    labels: list[str] | None = None,
    title: str = "",
    width: int = 40,
    char: str = "█",
) -> str:
    """Horizontal ASCII bar chart."""
    if labels is None:
        labels = [str(i) for i in range(len(values))]
    max_val = max(abs(v) for v in values) or 1
    max_label = max(len(l) for l in labels)
    lines = []
    if title:
        lines += [title.center(max_label + width + 6), ""]
    for label, val in zip(labels, values):
        bar_len = int(abs(val) / max_val * width)
        bar = char * bar_len
        lines.append(f"{label:>{max_label}} │ {bar:<{width}} {val:.2f}")
    return "\n".join(lines)


# ── Scatter (ASCII) ─────────────────────────────────────────────────────────

def scatter(
    x: list[float],
    y: list[float],
    width: int = 60,
    height: int = 20,
    title: str = "Scatter Plot",
) -> str:
    """Minimal ASCII scatter plot."""
    if not x or not y:
        return "(no data)"

    x_min, x_max = min(x), max(x)
    y_min, y_max = min(y), max(y)
    x_range = x_max - x_min or 1
    y_range = y_max - y_min or 1

    grid = [[" "] * width for _ in range(height)]

    for xi, yi in zip(x, y):
        col = int((xi - x_min) / x_range * (width - 1))
        row = height - 1 - int((yi - y_min) / y_range * (height - 1))
        grid[row][col] = "·"

    lines = [f" {title}"]
    lines.append(f" {y_max:>8.1f} ┤")
    for i, row in enumerate(grid):
        prefix = f"          │" if 0 < i < height - 1 else (
            f" {y_min:>8.1f} ┤" if i == height - 1 else f"          │"
        )
        lines.append(prefix + "".join(row))
    lines.append("          └" + "─" * width)
    lines.append(f"           {x_min:<10.1f}" + " " * (width - 24) + f"{x_max:>10.1f}")
    return "\n".join(lines)


# ── Progress / summary box ──────────────────────────────────────────────────

def box(title: str, items: dict, width: int = 44) -> str:
    """Pretty key-value summary box."""
    inner = width - 2
    top    = "╔" + "═" * inner + "╗"
    bottom = "╚" + "═" * inner + "╝"
    title_row = "║" + title.center(inner) + "║"
    divider   = "╠" + "═" * inner + "╣"
    lines = [top, title_row, divider]
    for k, v in items.items():
        line = f"  {k}: {v}"
        lines.append("║" + line.ljust(inner) + "║")
    lines.append(bottom)
    return "\n".join(lines)
