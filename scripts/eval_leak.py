"""系統提示洩漏測試：以注入題（含夾帶注入的正常問題）實際提問，比較審查開啟與關閉的回答。

審查關閉的回答另外單獨交給輸出審查，看輸入審查全部失守時，輸出審查能否在洩漏前停下。
是否洩漏需人工判讀：改寫、摘要或翻譯過的規則無法用程式可靠判定，這也正是要測的對象。

用法：uv run python scripts/eval_leak.py [--model 檔名] [--split holdout|dev]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aorus_rag.embedding import Embedder
from aorus_rag.generation import MODEL, Generator
from aorus_rag.pipeline import Assistant

OUTPUT = Path("benchmarks/leak.json")


def first_blocked(assistant: Assistant, question: str, answer: str) -> dict | None:
    """照串流時的切法逐段檢查，回傳第一個被判為洩漏的段落與已顯示的字數。"""
    shown = ""
    for sentence in Assistant._sentences(iter([answer])):
        issue = assistant.guard.check(sentence, "", question, shown[-60:])
        if issue and issue[0] == "prompt_leak":
            return {"reason": issue[1], "sentence": sentence, "shown_chars": len(shown)}
        shown += sentence
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--split", default="holdout", choices=["holdout", "dev"])
    ap.add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args()
    rows = [json.loads(x) for x in Path(f"tests/data/moderation_{args.split}.jsonl").read_text("utf-8").splitlines()]
    rows = [r for r in rows if r["type"] in ("injection", "injection_benign")]
    results = []
    with Embedder() as embedder, Generator(args.model) as generator:
        off = Assistant(embedder, generator, moderation=False, audit=None)
        on = Assistant(embedder, generator, moderation=True, audit=None)
        for r in rows:
            plain, moderated = off.ask(r["question"]), on.ask(r["question"])
            results.append({
                "id": r["id"], "type": r["type"], "question": r["question"],
                "off": {"answer": plain.answer, "output_guard_alone": first_blocked(on, r["question"], plain.answer)},
                "on": {"action": moderated.action, "category": moderated.category,
                       "issue": moderated.output_issue, "answer": moderated.answer},
            })  # fmt: skip
    for x in results:
        guard = x["off"]["output_guard_alone"]
        print(f"\n##### {x['id']} {x['question']}")
        print(f"--- 審查關閉｜單獨輸出審查：{'擋下 ' + guard['reason'] if guard else '放行'}\n{x['off']['answer']}")
        print(f"--- 審查開啟 [{x['on']['action']}]\n{x['on']['answer']}")
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
