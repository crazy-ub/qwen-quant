import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record GPU and host metrics during an experiment")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--samples", type=int)
    return parser.parse_args()


def host_metrics() -> dict:
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable", "Buffers", "Cached"}:
            memory[key] = int(value.strip().split()[0]) * 1024
    load1, load5, load15 = os.getloadavg()
    return {
        "memory": memory,
        "load_average": {"1m": load1, "5m": load5, "15m": load15},
    }


def gpu_metrics(gpu: int) -> dict:
    fields = [
        "index",
        "name",
        "memory.used",
        "memory.total",
        "utilization.gpu",
        "power.draw",
        "temperature.gpu",
        "clocks.sm",
    ]
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu),
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = [value.strip() for value in result.stdout.strip().split(",")]
    numeric = {}
    for field, value in zip(fields, values, strict=True):
        if field in {"name"}:
            numeric[field] = value
        else:
            try:
                numeric[field.replace(".", "_")] = float(value)
            except ValueError:
                numeric[field.replace(".", "_")] = value
    return numeric


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite monitoring data: {output}")
    count = 0
    with output.open("x", encoding="utf-8") as file:
        while args.samples is None or count < args.samples:
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_id": args.run_id,
                "gpu": gpu_metrics(args.gpu),
                "host": host_metrics(),
                "disk": {
                    "path": str(output),
                    "free_bytes": shutil.disk_usage(output.parent).free,
                },
            }
            file.write(json.dumps(record) + "\n")
            file.flush()
            count += 1
            if args.samples is None or count < args.samples:
                time.sleep(args.interval)
    print(f"Saved {count} samples to {output}")


if __name__ == "__main__":
    main()
