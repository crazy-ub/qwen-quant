import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI


PROMPTS = [
    {
        "id": "zh_general",
        "domain": "中文",
        "max_tokens": 2048,
        "content": "请用简明中文解释光合作用的过程，并说明光照、二氧化碳和水分别起什么作用。",
    },
    {
        "id": "en_general",
        "domain": "英文",
        "max_tokens": 2048,
        "content": "Explain the difference between a compiler and an interpreter to a new programmer, using one concrete example.",
    },
    {
        "id": "math",
        "domain": "数学",
        "max_tokens": 4096,
        "content": "一个长方形的长比宽多 5 厘米，周长是 46 厘米。求长和宽，并逐步验证答案。",
    },
    {
        "id": "code",
        "domain": "代码",
        "max_tokens": 4096,
        "content": "Write a Python function `find_duplicate(nums)` that returns any duplicated value in a list containing integers from 1 to n, where the list has n+1 elements. Use O(1) extra space and explain the algorithm.",
    },
    {
        "id": "long_context",
        "domain": "长文本",
        "max_tokens": 2048,
        "content": (
            "阅读下面的记录并回答问题。\n\n"
            + "\n".join(
                f"记录 {i:03d}：设备 A{(i * 17) % 97:02d} 在批次 B{(i * 13) % 89:02d} 中完成了 {(i * 19) % 101} 次检查。"
                for i in range(1, 161)
            )
            + "\n\n问题：记录 042 和记录 137 中，设备编号、批次编号和检查次数分别是什么？只输出这两条记录的内容。"
        ),
    },
    {
        "id": "json",
        "domain": "结构化输出",
        "max_tokens": 2048,
        "content": '将“张三，34 岁，城市为杭州，职业是算法工程师”转换为 JSON。只输出一个合法 JSON 对象，字段为 name、age、city、occupation，不要使用 Markdown 代码块。',
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-prompt BF16/quantized-model sanity checks")
    parser.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--model", default="/nas_data/models/Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--output",
        default="/nas_data/zhouk/qwen-quant/evaluation/accuracy_raw/bf16_fixed_prompts.json",
    )
    parser.add_argument("--request-timeout", type=float, default=3600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=args.request_timeout)
    started_at = datetime.now(timezone.utc)
    records = []

    for prompt in PROMPTS:
        request = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt["content"]}],
            "temperature": 0,
            "top_p": 1,
            "max_tokens": prompt["max_tokens"],
            "stream": False,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": True}},
        }
        print(f"[{prompt['id']}] requesting", flush=True)
        started = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=request["model"],
                messages=request["messages"],
                temperature=request["temperature"],
                top_p=request["top_p"],
                max_tokens=request["max_tokens"],
                stream=request["stream"],
                extra_body=request["extra_body"],
            )
            elapsed = time.perf_counter() - started
            choice = response.choices[0]
            message = choice.message.model_dump()
            record = {
                "id": prompt["id"],
                "domain": prompt["domain"],
                "request": request,
                "response": response.model_dump(),
                "elapsed_seconds": elapsed,
                "finish_reason": choice.finish_reason,
                "output_tokens": response.usage.completion_tokens if response.usage else None,
                "content": message.get("content"),
                "reasoning_content": message.get("reasoning"),
            }
            print(
                f"[{prompt['id']}] {elapsed:.2f}s, "
                f"output_tokens={record['output_tokens']}, finish={choice.finish_reason}",
                flush=True,
            )
        except Exception as error:
            record = {
                "id": prompt["id"],
                "domain": prompt["domain"],
                "request": request,
                "elapsed_seconds": time.perf_counter() - started,
                "error": f"{type(error).__name__}: {error}",
            }
            print(f"[{prompt['id']}] {record['error']}", flush=True)
        records.append(record)
        output = {
            "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "base_url": args.base_url,
            "model": args.model,
            "decoding": {"temperature": 0, "top_p": 1, "enable_thinking": True},
            "records": records,
            "summary": {
                "completed": sum("response" in record for record in records),
                "failed": sum("error" in record for record in records),
                "truncated": sum(record.get("finish_reason") == "length" for record in records),
                "empty_responses": sum(
                    "response" in record and not record.get("content") for record in records
                ),
            },
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    if any("error" in record for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
