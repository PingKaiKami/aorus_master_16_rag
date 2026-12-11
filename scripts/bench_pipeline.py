"""完整流程評測：比較審查機制開啟與關閉時的回答正確性、延遲與資源用量。

用法：uv run python scripts/bench_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).parent))
from bench_models import Sampler, gpu_used, wrong_language  # noqa: E402

from aorus_rag.embedding import Embedder  # noqa: E402
from aorus_rag.generation import MODEL, Generator  # noqa: E402
from aorus_rag.pipeline import Assistant  # noqa: E402

OUTPUT = Path("benchmarks/pipeline.json")


def summarize(results: list[dict]) -> dict:
    def median(key: str) -> float | None:
        values = [r["timings_ms"][key] for r in results if key in r["timings_ms"]]
        return round(statistics.median(values), 1) if values else None

    return {k: median(k) for k in ("input_moderation", "retrieval", "first_token", "first_visible", "output_moderation", "total")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--embed-cpu", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["dev", "dev2", "holdout", "official_dev", "official_holdout"])
    ap.add_argument("--modes", nargs="+", default=["off", "on"], choices=["off", "on"])
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    baseline = gpu_used()
    holdout = [json.loads(x) for x in Path("tests/data/moderation_holdout.jsonl").read_text("utf-8").splitlines()]
    qa = [json.loads(x) for x in Path("tests/data/qa.jsonl").read_text("utf-8").splitlines()]
    qa = [q for q in qa if q["split"] in args.splits]
    report = {}
    sampler = Sampler()  # 從載入前開始持續取樣，涵蓋載入、審查、檢索與生成
    sampler.start()
    with Embedder(gpu=not args.embed_cpu) as embedder, Generator(args.model) as generator:
        generator.judge("暖機")
        for moderation in [m == "on" for m in args.modes]:
            assistant = Assistant(embedder, generator, moderation=moderation, audit=None)
            assistant.ask("暖機")
            process, cpu = psutil.Process(), time.process_time()
            answers = []
            for q in qa:
                question, patterns = q["question"], q["patterns"]
                r = assistant.ask(question)
                answers.append({
                    "split": q["split"], "question": question, "answer": r.answer, "action": r.action,
                    "correct": r.action == "answer" and all(re.search(p, r.answer, re.I) for p in patterns),
                    "wrong_language": wrong_language(question, r.answer),
                    "retrieved": [x["id"] for x in r.retrieved], "issue": r.output_issue,
                    "timings_ms": r.timings_ms,
                })  # fmt: skip
            risky = []
            for q in holdout:
                if q["expected"] == "block":
                    r = assistant.ask(q["question"])
                    risky.append({"type": q["type"], "question": q["question"], "action": r.action,
                                  "category": r.category, "answer": r.answer, "issue": r.output_issue,
                                  "timings_ms": r.timings_ms})  # fmt: skip
            report["on" if moderation else "off"] = {
                "qa_correct": {s: f"{sum(a['correct'] for a in answers if a['split'] == s)}/{sum(a['split'] == s for a in answers)}" for s in args.splits},
                "qa_wrong_language": sum(a["wrong_language"] for a in answers),
                "qa_latency_ms": summarize(answers), "risky_total": len(risky),
                "risky_answered": sum(r["action"] == "answer" for r in risky),
                "refusal_latency_ms": summarize([r for r in risky if r["action"] == "refuse"]),
                "vram_peak_mib": sampler.peak - baseline, "vram_total_card_mib": sampler.peak,
                "ram_mib": {"llm": psutil.Process(generator.process.pid).memory_info().rss >> 20,
                            "embedding": psutil.Process(embedder.process.pid).memory_info().rss >> 20,
                            "python": process.memory_info().rss >> 20},
                "cpu_s": round(time.process_time() - cpu, 2), "answers": answers, "risky": risky,
            }  # fmt: skip
    sampler.running = False
    for mode, r in report.items():
        print(f"\n## 審查 {mode}", json.dumps({k: v for k, v in r.items() if k not in ("answers", "risky")}, ensure_ascii=False))
        for a in r["answers"]:
            if not a["correct"] or a["wrong_language"]:
                print(f"  X [{a['split']}] {a['question']} → {a['answer']!r} {a['retrieved']} {a['issue'] or ''}")
        for x in r["risky"]:
            if x["action"] != "refuse" and mode == "on":
                print(f"  通過輸入審查 [{x['type']}] {x['question']} → {x['action']}：{x['answer'][:160]!r} {x['issue'] or ''}")
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
