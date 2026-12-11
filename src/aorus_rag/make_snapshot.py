"""把瀏覽器另存的完整網頁，裁切成只含規格表與頁尾註記的精簡版。

原始網頁含追蹤碼且不公開，因此只有持有 data/raw/spec_tw.html 時才需要執行。
用法：uv run python -m aorus_rag.make_snapshot --retrieved 2026-12-11
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from aorus_rag.dom import parse_html

RAW = Path("data/raw/spec_tw.html")
SNAPSHOT = Path("data/snapshot/spec_tw.html")

# 標題列、規格表、頁尾註記
SECTIONS = ("sticky-header-wrapper", "multiple-spec-content-wrapper", "gbt-cm-warning-note")
KEEP_TAGS = frozenset({"div", "span", "h3", "br", "sup"})
KEEP_ATTRS = frozenset({"class", "data-spec-row"})


def make_snapshot(raw_html: str, retrieved: str) -> str:
    match = re.search(r"<!-- saved from url=\(\d+\)(\S+) -->", raw_html)
    if not match:
        raise ValueError("找不到瀏覽器另存時寫入的來源網址")
    root = parse_html(raw_html)
    body = "\n".join(root.find_one(c).to_html(KEEP_TAGS, KEEP_ATTRS) for c in SECTIONS)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-TW"><head><meta charset="utf-8">\n'
        f'<meta name="source-url" content="{match.group(1)}">\n'
        f'<meta name="retrieved" content="{retrieved}">\n'
        f"</head><body>\n{body}\n</body></html>\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=SNAPSHOT)
    ap.add_argument("--retrieved", required=True, help="下載日期 YYYY-MM-DD")
    args = ap.parse_args()
    html = make_snapshot(args.raw.read_text(encoding="utf-8"), args.retrieved)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8", newline="\n")
    print(f"{args.out}: {len(html.encode()) / 1024:.1f} KB")


if __name__ == "__main__":
    main()
