import contextlib
import json
import time
from pathlib import Path

import torch
from compressed_tensors.offload import disable_offloading
from compressed_tensors.utils import getattr_chain
from llmcompressor.modifiers.gptq.base import GPTQModifier
from llmcompressor.modifiers.gptq.gptq_quantize import quantize_weight
from llmcompressor.modifiers.gptq.helpers import (
    assign_batches,
    prepare_batch,
    update_batch_qparams,
)
from llmcompressor.utils.metric_logging import CompressionLogger
from loguru import logger
from pydantic import PrivateAttr


class MonitoredGPTQModifier(GPTQModifier):
    _monitor_path: Path | None = PrivateAttr(default=None)
    _run_id: str = PrivateAttr(default="unknown")
    _activation_stats: dict = PrivateAttr(default_factory=dict)
    _histograms: dict = PrivateAttr(default_factory=dict)
    _metric_records: list = PrivateAttr(default_factory=list)

    def set_monitoring(self, output: Path, run_id: str) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite layer metrics: {output}")
        self._monitor_path = output
        self._run_id = run_id

    def calibrate_module(self, module, args, _output, **kwargs):
        result = super().calibrate_module(module, args, _output, **kwargs)
        if self._monitor_path is None or not args or not torch.is_tensor(args[0]):
            return result
        count = self._activation_stats.get(module, {}).get("calls", 0)
        if count >= 16:
            return result
        values = args[0].detach().float().reshape(-1)
        if values.numel() == 0:
            return result
        sample = values[:: max(1, values.numel() // 65536)][:65536]
        absolute = sample.abs()
        quantiles = torch.quantile(absolute, torch.tensor([0.99, 0.999, 0.9999], device=absolute.device))
        previous = self._activation_stats.get(module, {})
        calls = previous.get("calls", 0) + 1
        normalized = sample / (sample.max() + 1e-12)
        histogram = torch.histc(normalized, bins=128, min=0, max=1).cpu().tolist()
        previous_histogram = previous.get("abs_normalized_histogram", [0] * 128)
        self._activation_stats[module] = {
            "calls": calls,
            "input_absmax": max(previous.get("input_absmax", 0), values.abs().max().item()),
            "input_std_sum": previous.get("input_std_sum", 0) + values.std().item(),
            "input_abs_p99_sum": previous.get("input_abs_p99_sum", 0) + quantiles[0].item(),
            "input_abs_p999_sum": previous.get("input_abs_p999_sum", 0) + quantiles[1].item(),
            "input_abs_p9999_sum": previous.get("input_abs_p9999_sum", 0) + quantiles[2].item(),
            "abs_normalized_histogram": [a + b for a, b in zip(previous_histogram, histogram, strict=True)],
        }
        return result

    def on_calibration_end(self, state, event, **kwargs):
        super().on_calibration_end(state, event, **kwargs)
        if self._monitor_path is None:
            return
        histogram_dir = self._monitor_path.parent / "histograms"
        histogram_dir.mkdir(parents=True, exist_ok=True)
        top_five = sorted(self._metric_records, key=lambda row: row["weight_relative_l2"], reverse=True)[:5]
        for record in top_five:
            name = record["layer_name"]
            payload = {"layer": record, **self._histograms[name]}
            path = histogram_dir / f"{name}.json"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    def _write_record(self, record: dict) -> None:
        if self._monitor_path is None:
            return
        with self._monitor_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
            file.flush()

    def compress_module_list(self, module_list):
        for batch in assign_batches(module_list, self.batched_quantization, self.block_size):
            quant_args = getattr_chain(batch[0], "quantization_scheme.weights")
            batch_qparams = [module.weight_observer.get_qparams() for module in batch]
            names = [self._module_names[module] for module in batch]
            logger.info(f"Quantizing {len(batch)} module(s): {names}")
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with (
                torch.no_grad(),
                disable_offloading(),
                contextlib.ExitStack() as ctx_stack,
            ):
                weights, hessians, scales, zero_points, global_scales = prepare_batch(
                    batch,
                    batch_qparams,
                    self._hessians,
                    self._num_samples,
                )
                original_weights = weights.clone()
                comp_loggers = [
                    ctx_stack.enter_context(CompressionLogger(module)) for module in batch
                ]
                quantized, losses, used_rtn_fallback = quantize_weight(
                    weights=weights,
                    hessians=hessians,
                    scale=scales,
                    zero_point=zero_points,
                    global_scale=global_scales,
                    quant_args=quant_args,
                    blocksize=self.block_size,
                    percdamp=self.dampening_frac,
                )
                for index, comp_logger in enumerate(comp_loggers):
                    comp_logger.set_results(name="GPTQ", loss=losses[index].item())
                    if used_rtn_fallback[index].item():
                        self._rtn_fallback_module_names.append(names[index])
                ctx_stack.close()
                update_batch_qparams(
                    batch,
                    quantized,
                    scales,
                    zero_points,
                    global_scales,
                    quant_args,
                )
                self._num_compressed_modules += len(batch)

            elapsed = time.perf_counter() - started
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else None
            for index, name in enumerate(names):
                original = original_weights[index].float()
                reconstructed = quantized[index].float()
                difference = original - reconstructed
                original_norm = original.norm().item()
                reconstructed_norm = reconstructed.norm().item()
                relative_l2 = difference.norm().item() / (original_norm + 1e-12)
                cosine = torch.nn.functional.cosine_similarity(
                    original.reshape(1, -1), reconstructed.reshape(1, -1)
                ).item()
                scale = scales[index].float()
                hessian_diag = hessians[index].diagonal().float()
                activation = self._activation_stats.get(batch[index], {})
                calls = activation.get("calls", 0)
                record = {
                    "run_id": self._run_id,
                    "layer_idx": int(name.split(".layers.")[1].split(".")[0]) if ".layers." in name else None,
                    "layer_name": name,
                    "w_bits": quant_args.num_bits,
                    "a_bits": getattr_chain(batch[index], "quantization_scheme.input_activations.num_bits", None),
                    "group_size": quant_args.group_size,
                    "weight_shape": list(original.shape),
                    "scale_shape": list(scale.shape),
                    "weight_relative_l2": relative_l2,
                    "weight_cosine": cosine,
                    "weight_rmse": difference.square().mean().sqrt().item(),
                    "weight_sqnr_db": 20 * torch.log10(torch.tensor(original_norm + 1e-12) / (difference.norm() + 1e-12)).item(),
                    "scale_min": scale.min().item(),
                    "scale_max": scale.max().item(),
                    "scale_nonfinite_count": (~torch.isfinite(scale)).sum().item(),
                    "scale_nonpositive_count": (scale <= 0).sum().item(),
                    "zero_point_nonfinite_count": (~torch.isfinite(zero_points[index].float())).sum().item() if zero_points is not None else None,
                    "hessian_diag_min": hessian_diag.min().item(),
                    "hessian_diag_max": hessian_diag.max().item(),
                    "hessian_diag_mean": hessian_diag.mean().item(),
                    "dampening_frac": self.dampening_frac,
                    "gptq_loss": losses[index].item(),
                    "rtn_fallback": used_rtn_fallback[index].item(),
                    "input_absmax": activation.get("input_absmax"),
                    "input_std": activation.get("input_std_sum", 0) / calls if calls else None,
                    "input_abs_p99": activation.get("input_abs_p99_sum", 0) / calls if calls else None,
                    "input_abs_p999": activation.get("input_abs_p999_sum", 0) / calls if calls else None,
                    "input_abs_p9999": activation.get("input_abs_p9999_sum", 0) / calls if calls else None,
                    "activation_samples": calls,
                    "batch_size": len(batch),
                    "elapsed_seconds": elapsed / len(batch),
                    "batch_elapsed_seconds": elapsed,
                    "gpu_peak_mb": peak_memory,
                    "status": "ok",
                }
                if record["scale_nonfinite_count"] or record["scale_nonpositive_count"]:
                    record["status"] = "invalid_scale"
                minimum = min(original.min().item(), reconstructed.min().item())
                maximum = max(original.max().item(), reconstructed.max().item())
                if maximum == minimum:
                    maximum = minimum + 1e-12
                scale_values = scale.flatten()
                scale_sample = scale_values[:: max(1, scale_values.numel() // 65536)][:65536]
                self._histograms[name] = {
                    "weight_bins": torch.linspace(minimum, maximum, 257).cpu().tolist(),
                    "original_counts": torch.histc(original, bins=256, min=minimum, max=maximum).cpu().tolist(),
                    "quantized_counts": torch.histc(reconstructed, bins=256, min=minimum, max=maximum).cpu().tolist(),
                    "activation_abs_normalized_counts": activation.get("abs_normalized_histogram"),
                    "scale_values": scale_sample.cpu().tolist(),
                }
                self._metric_records.append(record)
                self._write_record(record)
