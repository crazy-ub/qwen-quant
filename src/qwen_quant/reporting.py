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


def layer_charts(layers_path: Path, blocks_path: Path, histogram_dir: Path, output_dir: Path) -> None:
    layers = [json.loads(line) for line in layers_path.read_text().splitlines() if line.strip()]
    blocks = [json.loads(line) for line in blocks_path.read_text().splitlines() if line.strip()]
    if not layers:
        raise ValueError("No layer metrics")
    ordered = sorted(layers, key=lambda row: row["weight_relative_l2"], reverse=True)[:20]
    height = 90 + len(ordered) * 34
    maximum = max(row["weight_relative_l2"] for row in ordered) or 1
    content = ['<text x="500" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">Top 20 Layers by Weight Relative L2</text>']
    for index, row in enumerate(ordered):
        y = 60 + index * 34
        width = 650 * row["weight_relative_l2"] / maximum
        content.extend([
            f'<text x="300" y="{y + 14}" text-anchor="end" font-family="sans-serif" font-size="11">{html.escape(row["layer_name"])}</text>',
            f'<rect x="310" y="{y}" width="{width:.1f}" height="18" fill="#d62728"/>',
            f'<text x="{315 + width:.1f}" y="{y + 14}" font-family="sans-serif" font-size="11">{row["weight_relative_l2"]:.5g}</text>',
        ])
    write_svg(output_dir / "layer_top20.svg", content, 1000, height)

    heat_layers = sorted(layers, key=lambda row: (row["layer_idx"] is None, row["layer_idx"], row["layer_name"]))
    metrics = ["weight_relative_l2", "gptq_loss"]
    maxima = {metric: max(abs(row[metric]) for row in heat_layers) or 1 for metric in metrics}
    cell_height = 4
    content = ['<text x="400" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">Layer Error Heatmap</text>']
    for column, metric in enumerate(metrics):
        content.append(f'<text x="{250 + column * 260}" y="55" text-anchor="middle" font-family="sans-serif" font-size="12">{metric}</text>')
    for index, row in enumerate(heat_layers):
        for column, metric in enumerate(metrics):
            intensity = min(1, abs(row[metric]) / maxima[metric])
            color = int(255 - 190 * intensity)
            x = 120 + column * 260
            y = 65 + index * cell_height
            content.append(f'<rect x="{x}" y="{y}" width="240" height="{cell_height}" fill="rgb(255,{color},{color})"/>')
    write_svg(output_dir / "layer_error_heatmap.svg", content, 800, 85 + len(heat_layers) * cell_height)

    grouped = {}
    for row in blocks:
        grouped.setdefault(row["block_idx"], []).append(row["relative_l2"])
    indexes = sorted(grouped)
    rows = [{"timestamp": str(index)} for index in indexes]
    values = [sum(grouped[index]) / len(grouped[index]) for index in indexes]
    content = ['<text x="400" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">Block Output Drift</text>']
    content += line_panel(rows, values, 80, "Mean Relative L2", "#9467bd", "")
    write_svg(output_dir / "block_drift.svg", content, 800, 280)

    rows = [{"timestamp": row["layer_name"]} for row in heat_layers]
    content = ['<text x="400" y="30" text-anchor="middle" font-family="sans-serif" font-size="20">Layer Quantization Resources</text>']
    content += line_panel(rows, [row["elapsed_seconds"] for row in heat_layers], 80, "Average Seconds per Layer in Batch", "#1f77b4", "s")
    content += line_panel(rows, [row["gpu_peak_mb"] for row in heat_layers], 300, "Batch GPU Peak", "#d62728", "MiB")
    write_svg(output_dir / "layer_resources.svg", content, 800, 480)

    for path in histogram_dir.glob("*.json"):
        row = json.loads(path.read_text())
        counts = row["original_counts"]
        quantized = row["quantized_counts"]
        peak = max(counts + quantized) or 1
        content = [f'<text x="400" y="30" text-anchor="middle" font-family="sans-serif" font-size="16">Top-5 Weight Distribution: {html.escape(row["layer"]["layer_name"])}</text>']
        for index, (original_count, quantized_count) in enumerate(zip(counts, quantized, strict=True)):
            x = 60 + index * 2.6
            original_height = 180 * original_count / peak
            quantized_height = 180 * quantized_count / peak
            content.append(f'<rect x="{x:.1f}" y="{240 - original_height:.1f}" width="1.3" height="{original_height:.1f}" fill="#1f77b4"/>')
            content.append(f'<rect x="{x + 1.3:.1f}" y="{240 - quantized_height:.1f}" width="1.3" height="{quantized_height:.1f}" fill="#d62728"/>')
        content.append('<text x="400" y="270" text-anchor="middle" font-family="sans-serif" font-size="12">Blue: BF16; Red: reconstructed quantized</text>')
        write_svg(output_dir / f"{path.stem}_histogram.svg", content, 800, 300)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SVG charts from experiment artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    monitor = subparsers.add_parser("monitor")
    monitor.add_argument("--input", type=Path, required=True)
    monitor.add_argument("--output", type=Path, required=True)
    prompts = subparsers.add_parser("fixed-prompts")
    prompts.add_argument("--input", type=Path, required=True)
    prompts.add_argument("--output", type=Path, required=True)
    diagnostics = subparsers.add_parser("diagnostics")
    diagnostics.add_argument("--layers", type=Path, required=True)
    diagnostics.add_argument("--blocks", type=Path, required=True)
    diagnostics.add_argument("--histogram-dir", type=Path, required=True)
    diagnostics.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "monitor":
        monitor_chart(args.input, args.output)
        print(args.output)
    elif args.command == "fixed-prompts":
        fixed_prompts_chart(args.input, args.output)
        print(args.output)
    else:
        layer_charts(args.layers, args.blocks, args.histogram_dir, args.output_dir)
        print(args.output_dir)


if __name__ == "__main__":
    main()
