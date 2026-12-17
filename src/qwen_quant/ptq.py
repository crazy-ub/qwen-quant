import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from datasets import Dataset
from llmcompressor import oneshot
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, set_seed

from qwen_quant.gptq_monitor import MonitoredGPTQModifier


CONFIGS = {
    "q1": {"name": "w8a8", "weight_bits": 8, "activation_bits": 8, "weight_strategy": "channel"},
    "q2": {"name": "w4a16", "weight_bits": 4, "activation_bits": 16, "weight_strategy": "group"},
    "q3": {"name": "w4a8", "weight_bits": 4, "activation_bits": 8, "weight_strategy": "group"},
    "q4": {"name": "w4a4", "weight_bits": 4, "activation_bits": 4, "weight_strategy": "group"},
    "q5": {"name": "w8a4", "weight_bits": 8, "activation_bits": 4, "weight_strategy": "channel"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen3.5 INT PTQ with LLM Compressor")
    parser.add_argument("--config", choices=CONFIGS, required=True)
    parser.add_argument("--model", default="/nas_data/models/Qwen/Qwen3.5-9B")
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--monitor-dir", default="/nas_data/zhouk/qwen-quant/monitoring")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_tokens(path: Path, count: int, sequence_length: int) -> Dataset:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            token_ids = row["input_ids"]
            if len(token_ids) != sequence_length:
                raise ValueError(f"{row['id']} has {len(token_ids)} tokens, expected {sequence_length}")
            rows.append({"input_ids": token_ids, "attention_mask": [1] * sequence_length})
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError(f"Loaded {len(rows)} samples, expected {count}")
    return Dataset.from_list(rows)


def build_recipe(config: dict) -> MonitoredGPTQModifier:
    weights = QuantizationArgs(
        num_bits=config["weight_bits"],
        type="int",
        symmetric=True,
        strategy=config["weight_strategy"],
        group_size=128 if config["weight_strategy"] == "group" else None,
        dynamic=False,
    )
    input_activations = None
    if config["activation_bits"] != 16:
        input_activations = QuantizationArgs(
            num_bits=config["activation_bits"],
            type="int",
            symmetric=True,
            strategy="token",
            dynamic=True,
        )
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=weights,
        input_activations=input_activations,
    )
    return MonitoredGPTQModifier(
        config_groups={"group_0": scheme},
        ignore=["lm_head", "re:.*visual.*", "re:^mtp.*"],
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    config = CONFIGS[args.config]
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    dataset = load_tokens(Path(args.tokens), args.num_samples, args.sequence_length)

    print(f"Loading {args.model}", flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    recipe = build_recipe(config)
    monitor_dir = Path(args.monitor_dir) / output.name
    recipe.set_monitoring(monitor_dir / "layers.jsonl", output.name)
    run_metadata = {
        "config_id": args.config,
        "config": config,
        "model": args.model,
        "tokens": args.tokens,
        "output": args.output,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "sequence_length": args.sequence_length,
        "algorithm": "GPTQ",
        "monitoring_dir": str(monitor_dir),
        "quantization_tool": "llmcompressor==0.15.0",
        "started_at": started_at.isoformat(),
        "status": "running",
    }
    metadata_path = output.parent / f"{output.name}.run.json"
    metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")

    try:
        oneshot(
            model=model,
            processor=processor,
            dataset=dataset,
            recipe=recipe,
            max_seq_length=args.sequence_length,
            num_calibration_samples=args.num_samples,
            shuffle_calibration_samples=False,
            pad_to_max_length=False,
            save_compressed=True,
            output_dir=str(output),
        )
        run_metadata["status"] = "completed"
    except Exception as error:
        run_metadata["status"] = "failed"
        run_metadata["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        run_metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        run_metadata["elapsed_seconds"] = time.perf_counter() - started
        run_metadata["cuda_peak_memory_bytes"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        metadata_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[str(path.relative_to(output))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    artifact_manifest = {
        "run_id": output.name,
        "config_id": args.config,
        "seed": args.seed,
        "num_samples": args.num_samples,
        "total_bytes": sum(item["bytes"] for item in files.values()),
        "files": files,
    }
    (output / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "completed", "output": str(output), "total_bytes": artifact_manifest["total_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
