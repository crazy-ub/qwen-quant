import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit saved compressed-tensors checkpoints")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--layer-manifest", type=Path, default=Path("configs/layer_manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads((args.checkpoint / "config.json").read_text())
    index_path = args.checkpoint / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        weight_map = {name: "model.safetensors" for name in safe_open(args.checkpoint / "model.safetensors").keys()}
    expected = [name.removesuffix(".weight") for name in json.loads(args.layer_manifest.read_text())["quantized_layers"]]
    handles = {}
    tensors = {}
    for name, shard in weight_map.items():
        if shard not in handles:
            handles[shard] = safe_open(args.checkpoint / shard, framework="pt", device="cpu")
        tensors[name] = handles[shard]

    rows = []
    missing = []
    for layer in expected:
        scale_names = [name for name in (f"{layer}.weight_scale", f"{layer}.weight_scale_inv") if name in tensors]
        packed_names = [name for name in (f"{layer}.weight_packed", f"{layer}.weight") if name in tensors]
        if not scale_names or not packed_names:
            missing.append(layer)
            continue
        scale = tensors[scale_names[0]].get_tensor(scale_names[0])
        packed_name = packed_names[0]
        packed_slice = tensors[packed_name].get_slice(packed_name)
        zero_name = f"{layer}.weight_zero_point"
        zero_points = tensors[zero_name].get_tensor(zero_name) if zero_name in tensors else None
        nonfinite = (~torch.isfinite(scale)).sum().item()
        nonpositive = (scale <= 0).sum().item()
        row = {
            "layer_name": layer,
            "weight_storage_name": packed_name,
            "weight_storage_dtype": str(packed_slice.get_dtype()),
            "weight_storage_shape": list(packed_slice.get_shape()),
            "scale_name": scale_names[0],
            "scale_dtype": str(scale.dtype),
            "scale_shape": list(scale.shape),
            "scale_min": scale.min().item(),
            "scale_max": scale.max().item(),
            "scale_nonfinite_count": nonfinite,
            "scale_nonpositive_count": nonpositive,
            "zero_point_shape": list(zero_points.shape) if zero_points is not None else None,
            "status": "ok" if nonfinite == 0 and nonpositive == 0 else "invalid_scale",
        }
        rows.append(row)

    all_files = [path for path in args.checkpoint.rglob("*") if path.is_file()]
    report = {
        "checkpoint": str(args.checkpoint),
        "quantization_config": config.get("quantization_config"),
        "expected_layers": len(expected),
        "audited_layers": len(rows),
        "missing_layers": missing,
        "invalid_layers": [row["layer_name"] for row in rows if row["status"] != "ok"],
        "weight_storage_dtypes": dict(Counter(row["weight_storage_dtype"] for row in rows)),
        "total_checkpoint_bytes": sum(path.stat().st_size for path in all_files),
        "status": "passed" if not missing and all(row["status"] == "ok" for row in rows) else "failed",
        "layers": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"layers", "quantization_config"}}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
