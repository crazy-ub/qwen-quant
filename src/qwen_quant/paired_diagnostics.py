import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration
from transformers.utils.quantization_config import CompressedTensorsConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare BF16 and reconstructed quantized Qwen3.5 models")
    parser.add_argument("--baseline", default="/nas_data/models/Qwen/Qwen3.5-9B")
    parser.add_argument("--quantized", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--baseline-device", default="cuda:0")
    parser.add_argument("--quantized-device", default="cuda:1")
    return parser.parse_args()


def load_samples(path: Path, count: int) -> list[torch.Tensor]:
    samples = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            samples.append(torch.tensor(json.loads(line)["input_ids"], dtype=torch.long).unsqueeze(0))
            if len(samples) == count:
                break
    if len(samples) != count:
        raise ValueError(f"Loaded {len(samples)} samples, expected {count}")
    return samples


def activation_hook(name: str, stats: dict):
    def hook(_module, args, _output):
        if not args or not torch.is_tensor(args[0]):
            return
        values = args[0].detach().float().reshape(-1)
        if values.numel() == 0:
            return
        sample = values[:: max(1, values.numel() // 65536)][:65536].abs()
        quantiles = torch.quantile(sample, torch.tensor([0.99, 0.999, 0.9999], device=sample.device))
        previous = stats.get(name, {})
        calls = previous.get("calls", 0) + 1
        stats[name] = {
            "calls": calls,
            "input_absmax": max(previous.get("input_absmax", 0), values.abs().max().item()),
            "input_std_sum": previous.get("input_std_sum", 0) + values.std().item(),
            "input_abs_p99_sum": previous.get("input_abs_p99_sum", 0) + quantiles[0].item(),
            "input_abs_p999_sum": previous.get("input_abs_p999_sum", 0) + quantiles[1].item(),
            "input_abs_p9999_sum": previous.get("input_abs_p9999_sum", 0) + quantiles[2].item(),
        }
    return hook


def block_hook(name: str, outputs: dict):
    def hook(_module, _args, output):
        value = output[0] if isinstance(output, tuple) else output
        outputs[name] = value.detach().to("cpu", copy=True)
    return hook


def register_hooks(model: torch.nn.Module, activation_stats: dict, block_outputs: dict):
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and name.startswith("model.language_model.layers."):
            handles.append(module.register_forward_hook(activation_hook(name, activation_stats)))
        if re.fullmatch(r"model\.language_model\.layers\.\d+", name):
            handles.append(module.register_forward_hook(block_hook(name, block_outputs)))
    return handles


def load_model(path: str, device: str, quantized: bool):
    kwargs = {}
    if quantized:
        kwargs["quantization_config"] = CompressedTensorsConfig(dequantize=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map={"": device},
        **kwargs,
    )
    model.eval()
    return model


def drift(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    reference = reference.float().reshape(-1)
    candidate = candidate.float().reshape(-1)
    difference = reference - candidate
    reference_norm = reference.norm().item()
    return {
        "relative_l2": difference.norm().item() / (reference_norm + 1e-12),
        "cosine": F.cosine_similarity(reference.unsqueeze(0), candidate.unsqueeze(0)).item(),
        "rmse": difference.square().mean().sqrt().item(),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostics: {output}")
    output.mkdir(parents=True)
    samples = load_samples(Path(args.tokens), args.num_samples)
    baseline = load_model(args.baseline, args.baseline_device, False)
    quantized = load_model(args.quantized, args.quantized_device, True)
    baseline_activation = {}
    quantized_activation = {}
    baseline_blocks = {}
    quantized_blocks = {}
    handles = register_hooks(baseline, baseline_activation, baseline_blocks)
    handles += register_hooks(quantized, quantized_activation, quantized_blocks)
    block_rows = []
    probe_rows = []

    with torch.inference_mode():
        for sample_index, sample in enumerate(samples):
            baseline_blocks.clear()
            quantized_blocks.clear()
            baseline_output = baseline(sample.to(args.baseline_device), attention_mask=torch.ones_like(sample, device=args.baseline_device))
            reference_logits = baseline_output.logits[0, -1].float().cpu()
            quantized_output = quantized(sample.to(args.quantized_device), attention_mask=torch.ones_like(sample, device=args.quantized_device))
            candidate_logits = quantized_output.logits[0, -1].float().cpu()
            for name, reference in baseline_blocks.items():
                block_rows.append(
                    {
                        "sample_index": sample_index,
                        "block_name": name,
                        "block_idx": int(name.rsplit(".", 1)[1]),
                        **drift(reference, quantized_blocks[name]),
                    }
                )
            reference_log_probs = F.log_softmax(reference_logits, dim=-1)
            candidate_log_probs = F.log_softmax(candidate_logits, dim=-1)
            probe_rows.append(
                {
                    "sample_index": sample_index,
                    "logits_kl_baseline_to_quantized": F.kl_div(candidate_log_probs, reference_log_probs, log_target=True, reduction="sum").item(),
                    "top1_match": bool(reference_logits.argmax().item() == candidate_logits.argmax().item()),
                    "baseline_top1": reference_logits.argmax().item(),
                    "quantized_top1": candidate_logits.argmax().item(),
                }
            )
            print(f"sample {sample_index + 1}/{len(samples)} complete", flush=True)
            write_jsonl(output / "blocks.jsonl", block_rows)
            write_jsonl(output / "probes.jsonl", probe_rows)

    for handle in handles:
        handle.remove()
    layer_rows = []
    for name in sorted(baseline_activation):
        row = {"layer_name": name}
        for prefix, stats in (("baseline", baseline_activation), ("quantized", quantized_activation)):
            values = stats.get(name, {})
            calls = values.get("calls", 0)
            row[prefix] = {
                "calls": calls,
                "input_absmax": values.get("input_absmax"),
                "input_std": values.get("input_std_sum", 0) / calls if calls else None,
                "input_abs_p99": values.get("input_abs_p99_sum", 0) / calls if calls else None,
                "input_abs_p999": values.get("input_abs_p999_sum", 0) / calls if calls else None,
                "input_abs_p9999": values.get("input_abs_p9999_sum", 0) / calls if calls else None,
            }
        layer_rows.append(row)
    write_jsonl(output / "activations.jsonl", layer_rows)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "baseline": args.baseline,
        "quantized": args.quantized,
        "tokens": args.tokens,
        "num_samples": args.num_samples,
        "baseline_device": args.baseline_device,
        "quantized_device": args.quantized_device,
        "baseline_peak_memory_bytes": torch.cuda.max_memory_allocated(args.baseline_device),
        "quantized_peak_memory_bytes": torch.cuda.max_memory_allocated(args.quantized_device),
        "compute_dtype": "bfloat16",
        "quantized_loading": "dequantize=True",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
