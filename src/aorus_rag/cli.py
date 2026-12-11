"""互動式命令列。

用法：uv run aorus-chat                 # 進入對話
      uv run aorus-chat "電池多大？"     # 只問一題
      加上 --low-vram 改用較小的模型（約 2.6GB，預設約 4.1GB）
      加上 --explain 顯示審查判斷、引用資料與各階段耗時
"""

from __future__ import annotations

import argparse
import sys

from aorus_rag.embedding import Embedder
from aorus_rag.generation import LOW_VRAM_MODEL, MODEL, Generator
from aorus_rag.pipeline import Assistant, Result


def respond(assistant: Assistant, question: str, explain: bool) -> None:
    for item in assistant.stream(question):
        if isinstance(item, Result):
            print()
            if explain:
                print(f"  [結果] {item.action}｜{item.category}｜{item.reason}")
                print(f"  [引用] {', '.join(r['id'] for r in item.retrieved) or '無'}")
                if item.output_issue:
                    print(f"  [輸出審查] {item.output_issue['reason']}")
                print(f"  [耗時 ms] {item.timings_ms}")
        else:
            print(item, end="", flush=True)


def main() -> None:
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--low-vram", action="store_true")
    ap.add_argument("--no-moderation", action="store_true", help="關閉審查，僅供比較測試")
    args = ap.parse_args()
    print("載入模型中…", file=sys.stderr)
    with Embedder() as embedder, Generator(
        LOW_VRAM_MODEL if args.low_vram else MODEL
    ) as generator:
        assistant = Assistant(embedder, generator, moderation=not args.no_moderation)
        if args.question:
            respond(assistant, args.question, args.explain)
            return
        print("AORUS MASTER 16 AM6H 硬體助手，輸入 exit 離開。")
        while True:
            try:
                question = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                print("助手：", end="", flush=True)
                respond(assistant, question, args.explain)


if __name__ == "__main__":
    main()
