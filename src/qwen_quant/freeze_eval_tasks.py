import argparse
import shutil
from pathlib import Path

import lm_eval
import yaml


TASK_PATHS = {
    "wikitext": "wikitext",
    "mmlu_pro": "leaderboard/mmlu_pro",
    "ceval-valid": "ceval",
    "cmmlu": "cmmlu",
    "ifeval": "ifeval",
    "gsm8k": "gsm8k",
    "minerva_math500": "minerva_math",
    "humaneval": "humaneval",
    "mbpp": "mbpp",
    "ruler": "ruler",
}

REVISIONS = {
    "EleutherAI/wikitext_document_level": "647234772b9554e208af6c826f23b99e3cac88c8",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "ceval/ceval-exam": "617524a00b307ff6f9933702f724131fe12ca7ce",
    "haonan-li/cmmlu": "efcc940752ea4a1ea94d2727f11f83858d64fc8e",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "HuggingFaceH4/MATH-500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy lm-eval tasks with pinned dataset revisions")
    parser.add_argument("--output", type=Path, default=Path("configs/lm_eval_frozen"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    source_root = Path(lm_eval.__file__).parent / "tasks"
    manifest = {}
    for task, relative_path in TASK_PATHS.items():
        source = source_root / relative_path
        destination = args.output / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            source,
            destination,
            ignore=shutil.ignore_patterns("multilingual", "__pycache__"),
        )
        changed = []
        for path in destination.rglob("*"):
            if path.suffix not in {".yaml", ".yml", ""} or not path.is_file():
                continue
            lines = path.read_text().splitlines()
            output_lines = []
            revised = False
            for line in lines:
                output_lines.append(line)
                if not line.startswith("dataset_path:"):
                    continue
                dataset = line.split(":", 1)[1].split("#", 1)[0].strip().strip("\"'")
                revision = REVISIONS.get(dataset)
                if revision is not None:
                    output_lines.append("dataset_kwargs:")
                    output_lines.append(f"  revision: {revision}")
                    revised = True
            if not revised:
                continue
            path.write_text("\n".join(output_lines) + "\n")
            changed.append(str(path.relative_to(args.output)))
        manifest[task] = {"source": relative_path, "revised_configs": changed}
    (args.output / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Frozen tasks saved to {args.output}")


if __name__ == "__main__":
    main()
