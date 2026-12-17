import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


SOURCES = {
    "zh": {
        "path": "wikimedia/wikipedia",
        "name": "20231101.zh",
        "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
        "file": "20231101.zh/train-00000-of-00006.parquet",
        "format": "parquet",
        "split": "train",
    },
    "en": {
        "path": "allenai/c4",
        "name": "en.noblocklist",
        "revision": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
        "file": "en.noblocklist/c4-train.00000-of-01024.json.gz",
        "format": "json",
        "split": "train",
    },
    "math": {
        "path": "nvidia/OpenMathInstruct-2",
        "name": None,
        "revision": "469216e3f46f4dacf476b382e192485ea51a143e",
        "file": "data/train-00000-of-00032.parquet",
        "format": "parquet",
        "split": "train",
    },
    "code": {
        "path": "AI-ModelScope/starcoderdata",
        "name": "python",
        "revision": "5c1ad710131b19be86884837b03d3bca390df768",
        "file": "python/train-00000-of-00059.parquet",
        "local_file": "/nas_data/zhouk/qwen-quant/datasets/starcoderdata/python/train-00000-of-00059.parquet",
        "expected_sha256": "407cf6628d01fe2da72ac301d669fc99a75b223a1defe71a48ab583dcb047c70",
        "format": "parquet",
        "split": "train",
    },
}

DEFAULT_COUNTS = {"zh": 154, "en": 154, "math": 102, "code": 102}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build frozen Qwen3.5 calibration token sequences")
    parser.add_argument("--model", default="/nas_data/models/Qwen/Qwen3.5-9B")
    parser.add_argument("--output-dir", default="/nas_data/zhouk/qwen-quant/calibration")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--limit-per-domain", type=int)
    parser.add_argument("--domains", nargs="+", choices=list(SOURCES))
    parser.add_argument("--shuffle-buffer", type=int, default=1000)
    return parser.parse_args()


def extract_text(domain: str, example: dict) -> str:
    if domain in {"zh", "en"}:
        return example["text"]
    if domain == "math":
        return f"{example['problem']}\n\n{example['generated_solution']}"
    return example["content"]


def clean_text(text: str) -> str | None:
    text = text.replace("\x00", "").strip()
    if len(text) < 32 or text.count(chr(0xFFFD)) / len(text) > 0.01:
        return None
    return text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def domain_samples(
    domain: str,
    count: int,
    tokenizer,
    seed: int,
    sequence_length: int,
    shuffle_buffer: int,
    seen_hashes: set[str],
) -> tuple[list[dict], dict]:
    source = SOURCES[domain]
    if "local_file" in source:
        local_file = source["local_file"]
        actual_hash = sha256_file(Path(local_file))
        if actual_hash != source["expected_sha256"]:
            raise ValueError(f"{domain}: unexpected source hash {actual_hash}")
    else:
        local_file = hf_hub_download(
            repo_id=source["path"],
            repo_type="dataset",
            revision=source["revision"],
            filename=source["file"],
        )
    stream = load_dataset(
        source["format"],
        data_files=local_file,
        split=source["split"],
        streaming=True,
    )
    stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)
    rng = random.Random(seed)
    eos_id = tokenizer.eos_token_id
    samples = []
    stats = Counter()
    pending_ids = []
    pending_sources = []
    pending_hashes = []

    for source_index, example in enumerate(stream):
        stats["source_documents_read"] += 1
        text = clean_text(extract_text(domain, example))
        if text is None:
            stats["filtered_documents"] += 1
            continue
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text_hash in seen_hashes:
            stats["duplicate_documents"] += 1
            continue
        seen_hashes.add(text_hash)
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        token_ids = tokenizer(formatted, add_special_tokens=False, padding=False)["input_ids"]
        if not token_ids:
            stats["filtered_documents"] += 1
            continue

        if not pending_ids and len(token_ids) >= sequence_length:
            start = rng.randint(0, len(token_ids) - sequence_length)
            selected = token_ids[start : start + sequence_length]
            source_indexes = [source_index]
            source_hashes = [text_hash]
            crop_start = start
            stats["random_crops"] += 1
        else:
            pending_ids.extend(token_ids)
            pending_ids.append(eos_id)
            pending_sources.append(source_index)
            pending_hashes.append(text_hash)
            if len(pending_ids) < sequence_length:
                continue
            selected = pending_ids[:sequence_length]
            source_indexes = pending_sources
            source_hashes = pending_hashes
            crop_start = 0
            stats["eos_concatenations"] += 1

        assert len(selected) == sequence_length
        sample_text = tokenizer.decode(selected, clean_up_tokenization_spaces=False)
        samples.append(
            {
                "domain": domain,
                "domain_sample_index": len(samples),
                "text": sample_text,
                "source_document_indexes": source_indexes,
                "source_text_sha256": source_hashes,
                "crop_start_token": crop_start,
                "token_ids": selected,
            }
        )
        stats["produced_sequences"] += 1
        pending_ids = []
        pending_sources = []
        pending_hashes = []
        if len(samples) == count:
            break

    if len(samples) != count:
        raise RuntimeError(f"{domain}: produced {len(samples)} sequences, expected {count}")
    return samples, dict(stats)


def main() -> None:
    args = parse_args()
    counts = {
        domain: args.limit_per_domain if args.limit_per_domain is not None else count
        for domain, count in DEFAULT_COUNTS.items()
        if args.domains is None or domain in args.domains
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    total = sum(counts.values())
    output_dir = Path(args.output_dir) / f"seed{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"calibration_qwen35_seed{args.seed}_n{total}_len{args.sequence_length}"
    text_path = output_dir / f"{stem}.jsonl"
    token_path = output_dir / f"{stem}.tokens"
    manifest_path = output_dir / f"{stem}.manifest.json"
    for path in (text_path, token_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen artifact: {path}")

    all_samples = []
    domain_stats = {}
    seen_hashes = set()
    for domain, count in counts.items():
        domain_seed = args.seed * 100 + list(DEFAULT_COUNTS).index(domain) + 1
        print(f"[{domain}] generating {count} sequences with seed={domain_seed}", flush=True)
        samples, stats = domain_samples(
            domain,
            count,
            tokenizer,
            domain_seed,
            args.sequence_length,
            args.shuffle_buffer,
            seen_hashes,
        )
        all_samples.extend(samples)
        domain_stats[domain] = {"seed": domain_seed, **stats}

    random.Random(args.seed).shuffle(all_samples)
    with text_path.open("w", encoding="utf-8") as text_file, token_path.open("w", encoding="utf-8") as token_file:
        for index, sample in enumerate(all_samples):
            sample_id = f"seed{args.seed}-{index:04d}"
            token_ids = sample.pop("token_ids")
            text_file.write(json.dumps({"id": sample_id, **sample}, ensure_ascii=False) + "\n")
            token_file.write(json.dumps({"id": sample_id, "input_ids": token_ids}) + "\n")

    chat_template_path = Path(args.model) / "chat_template.jinja"
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model,
        "tokenizer_sha256": sha256_file(Path(args.model) / "tokenizer.json"),
        "chat_template_sha256": sha256_file(chat_template_path),
        "chat_template_kwargs": {"add_generation_prompt": True, "enable_thinking": True},
        "sources": SOURCES,
        "seed": args.seed,
        "shuffle_seed": args.seed,
        "sequence_length": args.sequence_length,
        "total_sequences": total,
        "total_tokens": total * args.sequence_length,
        "domain_counts": counts,
        "domain_stats": domain_stats,
        "global_sample_order": [f"seed{args.seed}-{index:04d}" for index in range(total)],
        "padding": False,
        "evaluation_overlap": {"status": "pending_evaluation_corpus_freeze"},
        "files": {
            text_path.name: sha256_file(text_path),
            token_path.name: sha256_file(token_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"jsonl": str(text_path), "tokens": str(token_path), "manifest": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
