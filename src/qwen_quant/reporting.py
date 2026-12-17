import argparse
import html
import json
from pathlib import Path


SVG_HEADER = '<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n<rect width="100%" height="100%" fill="white"/>\n'


def write_svg(path: Path, content: list[str], width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SVG_HEADER.format(width=width, height=height) + "\n".join(content) + "\n</svg>\n")


def line_panel(rows: list[dict], values: list[float], top: int, title: str, color: str, unit: str) -> list[str]:
    left, right, height = 90, 710, 130
    minimum, maximum = min(values), max(values)
    spread = maximum - minimum or 1
    points = []
    for index, value in enumerate(values):
        x = left + (right - left) * index / max(1, len(values) - 1)
        y = top + height - (value - minimum) / spread * height
        points.append(f"{x:.1f},{y:.1f}")
    content = [
        f'<text x="400" y="{top - 12}" text-anchor="middle" font-family="sans-serif" font-size="16">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + height}" x2="{right}" y2="{top + height}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + height}" stroke="#333"/>',
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>',
        f'<text x="{left - 8}" y="{top + 5}" text-anchor="end" font-family="sans-serif" font-size="11">{maximum:.1f} {html.escape(unit)}</text>',
        f'<text x="{left - 8}" y="{top + height + 5}" text-anchor="end" font-family="sans-serif" font-size="11">{minimum:.1f} {html.escape(unit)}</text>',
        f'<text x="{left}" y="{top + height + 20}" font-family="sans-serif" font-size="11">{html.escape(rows[0]["timestamp"])}</text>',
        f'<text x="{right}" y="{top + height + 20}" text-anchor="end" font-family="sans-serif" font-size="11">{html.escape(rows[-1]["timestamp"])}</text>',
    ]
    return content


def monitor_chart(input_path: Path, output_path: Path) -> None:
    rows = [json.loads(line) for line in input_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No monitoring samples")
    content = [
        '<text x="400" y="30" text-anchor="middle" font-family="sans-serif" font-size="22">Experiment Monitoring</text>'
    ]
    content += line_panel(rows, [row["gpu"]["memory_used"] for row in rows], 75, "GPU Memory", "#1f77b4", "MiB")
    content += line_panel(rows, [row["gpu"]["utilization_gpu"] for row in rows], 275, "GPU Utilization", "#2ca02c", "%")
    content += line_panel(rows, [row["gpu"]["power_draw"] for row in rows], 475, "GPU Power", "#d62728", "W")
    write_svg(output_path, content, 800, 660)


def fixed_prompts_chart(input_path: Path, output_path: Path) -> None:
    data = json.loads(input_path.read_text())
    records = data["records"]
    labels = [record["id"] for record in records]
    latencies = [record["elapsed_seconds"] for record in records]
    tokens = [record["output_tokens"] for record in records]
    width, row_height = 980, 42
    height = 110 + row_height * len(records)
    content = [
        '<text x="490" y="32" text-anchor="middle" font-family="sans-serif" font-size="20">Fixed-prompt BF16 Baseline</text>',
        '<text x="480" y="60" text-anchor="middle" font-family="sans-serif" font-size="13">Elapsed seconds (blue) and output tokens (green)</text>',
    ]
    max_latency = max(latencies)
    max_tokens = max(tokens)
    for index, (label, latency, token_count) in enumerate(zip(labels, latencies, tokens, strict=True)):
        y = 90 + index * row_height
        latency_width = 360 * latency / max_latency
        token_width = 180 * token_count / max_tokens
        content.extend(
            [
                f'<text x="145" y="{y + 16}" text-anchor="end" font-family="sans-serif" font-size="13">{html.escape(label)}</text>',
                f'<rect x="160" y="{y}" width="{latency_width:.1f}" height="18" fill="#1f77b4"/>',
                f'<text x="{165 + latency_width:.1f}" y="{y + 14}" font-family="sans-serif" font-size="12">{latency:.2f}s</text>',
                f'<rect x="650" y="{y}" width="{token_width:.1f}" height="18" fill="#2ca02c"/>',
                f'<text x="{655 + token_width:.1f}" y="{y + 14}" font-family="sans-serif" font-size="12">{token_count}</text>',
            ]
        )
    write_svg(output_path, content, width, height)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SVG charts from experiment artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    monitor = subparsers.add_parser("monitor")
    monitor.add_argument("--input", type=Path, required=True)
    monitor.add_argument("--output", type=Path, required=True)
    prompts = subparsers.add_parser("fixed-prompts")
    prompts.add_argument("--input", type=Path, required=True)
    prompts.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "monitor":
        monitor_chart(args.input, args.output)
    else:
        fixed_prompts_chart(args.input, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
