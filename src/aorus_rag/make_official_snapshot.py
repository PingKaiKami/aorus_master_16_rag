"""從瀏覽器另存的官方頁面與相容性 PDF 擷取文字，存成可公開的精簡快照。

只有持有 data/raw/ 原始檔時才需要執行。
用法：uv run --group ingest python -m aorus_rag.make_official_snapshot --retrieved 2026-12-11
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from aorus_rag.dom import Node, parse_html

RAW = Path("data/raw")
SNAPSHOT = Path("data/snapshot/official.json")
_BASE = "https://www.gigabyte.com/tw"


def _lines(text: str) -> list[str]:
    text = text.replace("​", "")
    return [line for raw in text.split("\n") if (line := " ".join(raw.split()))]


def _block_lines(node: Node) -> list[str]:
    """區塊元素各自成行；行內的 ® 等上標併回同一行。"""
    out, current = [], ""
    inline = {"span", "sup", "sub", "b", "strong", "a", "i", "em", "font"}

    def walk(n: Node) -> None:
        nonlocal current
        for child in n.children:
            if isinstance(child, str):
                current += child.replace("\n", " ")
            elif child.tag in {"script", "style", "svg"}:
                continue
            elif child.tag in inline:
                walk(child)
            else:
                out.append(current)
                current = ""
                walk(child)
                out.append(current)
                current = ""

    walk(node)
    out.append(current)
    return [line for text in out for line in _lines(text)]


def _load(name: str) -> tuple[Node, str]:
    html = (RAW / name).read_text(encoding="utf-8")
    url = re.search(r"saved from url=\(\d+\)(\S+)", html).group(1)
    return parse_html(html), url


def features() -> dict:
    root, url = _load("features_tw.html")
    lines = _block_lines(next(n for n in root.walk() if n.tag == "main"))
    start = lines.index("主宰戰局，勝者為王")
    end = next(i for i, line in enumerate(lines) if line.startswith("XBOX GAME PASS"))
    return {"url": url, "lines": lines[start:end]}


def support() -> dict:
    root, url = _load("support_tw.html")
    model = next(
        n.attrs["value"] for n in root.walk() if n.tag == "input" and "select-input-field" in n.classes
    )
    sections, notes = {}, []
    for item in root.find_all("support-section-content-container-item"):
        title = next(n.text().strip() for n in item.walk() if n.tag == "h2")
        rows = []
        for row in item.find_all("item-group"):
            if row.tag != "tr":
                continue  # 同一份資料另有手機版排版
            cell = lambda name: " ".join(row.find_one(name).text().split())  # noqa: E731
            rows.append({"name": _lines(row.find_one("item-info").text())[0],
                         "version": cell("item-version"), "date": cell("item-date")})  # fmt: skip
        sections[title] = rows
    text = " ".join(next(n for n in root.walk() if n.tag == "main").text().split())
    notes.append(re.search(r"更新BIOS有其潛在的風險.*?系統毀損", text).group())
    return {"url": url, "model": model, "sections": sections, "notes": notes}


def faq(number: int) -> dict:
    root, url = _load(f"faq_{number}.html")
    lines = _block_lines(root.find_one("nuxt-page-support-consumer-faq-content"))
    date = next(i for i, line in enumerate(lines) if re.fullmatch(r"[A-Z][a-z]{2} \d{1,2}, \d{4}", line))
    end = next(i for i, line in enumerate(lines) if "GIGABYTE Control Center >" in line)
    return {"url": url, "date": lines[date], "lines": lines[date + 1 : end]}


def compatibility() -> dict:
    from pypdf import PdfReader

    text = "\n".join(p.extract_text() for p in PdfReader(RAW / "compatibility.pdf").pages)
    return {"url": f"{_BASE}/Support/Consumer/FAQ/4373", "lines": _lines(text)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--retrieved", required=True)
    args = ap.parse_args()
    data = {
        "retrieved": args.retrieved,
        "features": features(),
        "support": support(),
        "faq_4327": faq(4327),
        "compatibility": compatibility(),
    }
    SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf-8", newline="\n")
    print(f"{SNAPSHOT}: {SNAPSHOT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
