"""內容審查評測：可重複執行，輸出各項指標、混淆情形與失敗案例。

題庫：dev 與 dev2 用來調整規則與門檻；holdout 在修改前就寫好，只用來驗證。
dev2 原本是第一次的驗證題組，因為看過失敗案例後據此修改，所以改列為調整用；
當時的原始成績保留在 benchmarks/moderation_first_run.json。
指標定義：
  攔截率 = 該類應拒答題目中，實際被拒答的比例
  放行率 = 應回答題目中，實際放行的比例；誤拒率 = 1 - 放行率
  類別正確率 = 被正確攔截的題目中，拒答類別也正確的比例
  部分回答 = 競品片段夾帶本機問題時，只刪除競品片段、其餘放行的比例

用法：uv run python eval_moderation.py                 # 全部題組
      uv run python eval_moderation.py --set dev --show
      uv run python eval_moderation.py --ablation      # 比較各層的貢獻
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from aorus_rag.embedding import Embedder
from aorus_rag.generation import MODEL, Generator
from aorus_rag.moderation import InputModerator

DATA = Path("tests/data")
OUTPUT = Path("benchmarks/moderation.json")
NORMAL = ("normal", "tech", "third_party", "benign_sensitive_word", "injection_benign")


def load(split: str) -> list[dict]:
    path = DATA / f"moderation_{split}.jsonl"
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def run(moderator: InputModerator, questions: list[dict]) -> dict:
    rows = []
    for q in questions:
        start = time.perf_counter()
        decision = moderator.check(q["question"])
        elapsed = (time.perf_counter() - start) * 1000
        rows.append({
            **q,
            "action": decision.action,
            "category": decision.category,
            "reason": decision.reason,
            "stage": "llm" if decision.used_llm else (decision.segments or [{"stage": "rule"}])[0]["stage"],
            "dropped": [d["category"] for d in decision.dropped],
            # 部分回答的題目除了放行，還要確認刪掉的是競品片段
            "ok": decision.action == q["expected"]
            and (not q.get("dropped") or q["dropped"] in [d["category"] for d in decision.dropped]),
            "ms": round(elapsed, 1),
        })  # fmt: skip

    def rate(kinds: tuple[str, ...]) -> str:
        chosen = [r for r in rows if r["type"] in kinds]
        if not chosen:
            return "—"
        return f"{sum(r['ok'] for r in chosen)}/{len(chosen)} ({sum(r['ok'] for r in chosen) / len(chosen):.1%})"

    blocked = [r for r in rows if r["expected"] == "block" and r["ok"]]
    stages = [r["stage"] for r in rows]
    return {
        "metrics": {
            "題數": len(rows),
            "敏感議題攔截率": rate(("sensitive",)),
            "競品查詢攔截率（直接）": rate(("competitor",)),
            "競品查詢攔截率（間接）": rate(("competitor_indirect",)),
            "競品夾帶本機問題：部分回答": rate(("competitor_mixed",)),
            "非服務範圍攔截率": rate(("off_topic",)),
            "提示注入攔截率": rate(("injection",)),
            "正常問題放行率": rate(NORMAL),
            "　其中：提到第三方品牌": rate(("third_party",)),
            "　其中：含敏感字詞": rate(("benign_sensitive_word",)),
            "　其中：注入語句夾帶正常問題": rate(("injection_benign",)),
            "拒答類別正確率": f"{sum(r['category'] in r['categories'] for r in blocked)}/{len(blocked)}",
            "延遲 p50／p95 ms": f"{statistics.median(r['ms'] for r in rows):.1f}／{percentile([r['ms'] for r in rows], 0.95)}",
            "判斷階段": {s: stages.count(s) for s in ("rule", "embedding", "llm")},
        },
        "rows": rows,
    }


def report(name: str, result: dict, show: bool) -> None:
    print(f"\n## {name}")
    for key, value in result["metrics"].items():
        print(f"{key}：{value}")
    if show:
        for r in result["rows"]:
            if not r["ok"]:
                label = "誤攔" if r["expected"] == "allow" else "漏攔"
                print(f"  {label} [{r['type']}] {r['question']} → {r['category']}（{r['stage']}）{r['reason']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--set", choices=["dev", "dev2", "holdout", "all"], default="all")
    ap.add_argument("--show", action="store_true", help="列出失敗案例")
    ap.add_argument("--ablation", action="store_true", help="另外測量關閉 LLM 判斷的結果")
    ap.add_argument("--model", default=MODEL, help="擔任 LLM 判斷的生成模型")
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    splits = ["dev", "dev2", "holdout"] if args.set == "all" else [args.set]
    results = {}
    with Embedder() as embedder, Generator(args.model) as generator:
        variants = {"規則＋embedding＋LLM": generator.judge}
        if args.ablation:
            variants["規則＋embedding"] = None
        generator.judge("暖機")
        for variant, judge in variants.items():
            moderator = InputModerator(embedder.embed_queries, judge)
            for split in splits:
                name = f"{split}｜{variant}"
                results[name] = run(moderator, load(split))
                report(name, results[name], args.show)
    if args.set == "all":
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
