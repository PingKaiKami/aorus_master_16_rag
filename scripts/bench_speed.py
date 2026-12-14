"""生成速度評測：首 token 延遲（TTFT）與每秒 token 數（TPS），短回答與長回答分開量。

一般問答的回答很短（中位數約 20 token），只靠它算 TPS 會被固定開銷主導，因此另外準備會產生長回答的題目
（完整規格介紹、逐項說明），回答長度接近上限 1024 token。兩組都比較審查開啟與關閉，看輸出審查是否拖慢生成。

TPS 取自 llama.cpp 回報的 predicted_per_second（只算生成階段）；「使用者看到的速度」則是
輸出 token 數除以「第一段文字出現」到「回答結束」的時間，包含輸出審查逐段檢查的等待。

用法：uv run python scripts/bench_speed.py
      uv run python scripts/bench_speed.py --model gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf --out benchmarks/speed_gemma.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_models import Sampler, gpu_used  # noqa: E402

from aorus_rag.embedding import Embedder  # noqa: E402
from aorus_rag.generation import MODEL, Generator  # noqa: E402
from aorus_rag.pipeline import Assistant  # noqa: E402

OUTPUT = Path("benchmarks/speed.json")
QA = Path("tests/data/qa.jsonl")
# 會產生長回答的題目。不放在問答正確率的題庫中，只用來量速度
LONG = [
    "介紹 BYH 的完整規格",
    "請逐項列出 BZH 的所有規格",
    "Introduce the BXH and list every specification",
    "詳細說明這台的散熱設計與各項相關功能",
    "三個型號的規格分別是什麼？請完整列出",
    "List all the ports on this laptop and explain what each one is for",
]


def median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def run(assistant: Assistant, questions: list[str]) -> dict:
    rows = []
    for question in questions:
        r = assistant.ask(question)
        if r.action != "answer" or not r.generation:
            rows.append({"question": question, "action": r.action, "issue": r.output_issue})
            continue
        t, g = r.timings_ms, r.generation
        streaming_ms = t["total"] - t["first_visible"]
        rows.append({
            "question": question, "action": r.action, **g,
            "ttft_ms": t["first_token"], "first_visible_ms": t["first_visible"], "total_ms": t["total"],
            # 第一段之後的 token 才是在這段時間內顯示的。短回答在審查開啟時幾乎一次顯示完，算出的速度沒有意義
            "visible_tps": round((g["output_tokens"] - 1) / streaming_ms * 1000, 1)
            if streaming_ms > 0 and g["output_tokens"] >= 100 else None,
        })  # fmt: skip
    done = [r for r in rows if "tps" in r]
    return {
        "answered": f"{len(done)}/{len(rows)}",
        "truncated": sum(r["truncated"] for r in done),
        "output_tokens_p50": median([r["output_tokens"] for r in done]),
        "output_tokens_max": max((r["output_tokens"] for r in done), default=None),
        "prompt_tokens_p50": median([r["prompt_tokens"] for r in done]),
        "cached_tokens_p50": median([r["cached_tokens"] for r in done]),
        "prompt_ms_p50": median([r["prompt_ms"] for r in done]),
        "ttft_ms_p50": median([r["ttft_ms"] for r in done]),
        "first_visible_ms_p50": median([r["first_visible_ms"] for r in done]),
        "total_ms_p50": median([r["total_ms"] for r in done]),
        "tps_p50": median([r["tps"] for r in done]),
        "tps_min": min((r["tps"] for r in done), default=None),
        "visible_tps_p50": median([r["visible_tps"] for r in done if r["visible_tps"]]),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--embed-cpu", action="store_true")
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    rows = [json.loads(line) for line in QA.read_text("utf-8").splitlines()]
    qa = [q["question"] for q in rows if q["split"] in ("holdout", "official_holdout")]  # 驗證 75 題
    baseline = gpu_used()
    sampler = Sampler()
    sampler.start()
    report: dict = {"model": args.model, "embedding_on_gpu": not args.embed_cpu}
    with Embedder(gpu=not args.embed_cpu) as embedder, Generator(args.model) as generator:
        generator.judge("暖機")
        for moderation in (False, True):
            assistant = Assistant(embedder, generator, moderation=moderation, audit=None)
            assistant.ask("暖機")
            mode = "on" if moderation else "off"
            report[mode] = {"short": run(assistant, qa), "long": run(assistant, LONG)}
    sampler.running = False
    report["vram_peak_mib"] = sampler.peak - baseline
    for mode in ("off", "on"):
        for kind in ("short", "long"):
            summary = {k: v for k, v in report[mode][kind].items() if k != "rows"}
            print(f"審查 {mode}｜{kind}：{json.dumps(summary, ensure_ascii=False)}")
            for r in report[mode][kind]["rows"]:
                if "tps" not in r:
                    print(f"  未完整回答：{r['question']} → {r['action']} {r.get('issue') or ''}")
    print(f"VRAM 峰值（整張卡增量）：{report['vram_peak_mib']} MiB")
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
