"""把精簡版規格頁解析成結構化 JSON。

網頁結構與預期不符時直接報錯，不猜測：規格錯位（例如把 BYH 的顯示卡配給 BZH）
比解析失敗更難察覺。
用法：uv run python -m aorus_rag.parse_spec
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from aorus_rag.dom import Node, parse_html

SNAPSHOT = Path("data/snapshot/spec_tw.html")
OUTPUT = Path("data/processed/spec.json")

PRODUCT = "AORUS MASTER 16 AM6H"

# 網頁欄位名稱 → (程式用 key, 英文名稱)。英文名稱為自行對照，用於支援英文提問。
FIELDS = {
    "作業系統": ("os", "Operating System"),
    "中央處理器": ("cpu", "CPU"),
    "顯示晶片": ("gpu", "Graphics"),
    "顯示器": ("display", "Display"),
    "記憶體": ("memory", "Memory"),
    "儲存裝置": ("storage", "Storage"),
    "鍵盤種類": ("keyboard", "Keyboard"),
    "連接埠": ("ports", "I/O Ports"),
    "音效": ("audio", "Audio"),
    "通訊": ("communications", "Communications"),
    "視訊鏡頭": ("webcam", "Webcam"),
    "安全裝置": ("security", "Security"),
    "電池": ("battery", "Battery"),
    "變壓器": ("adapter", "Power Adapter"),
    "尺寸": ("dimensions", "Dimensions"),
    "重量": ("weight", "Weight"),
    "顏色": ("color", "Color"),
}

_SECTION = re.compile(r"^(.+ Side):$")


def parse_cell(text: str) -> dict:
    """把一格內容拆成規格項目與註記；連接埠的 Left/Right Side 保留為 section。"""
    items, notes, section = [], [], None
    for line in text.split("\n"):
        line = " ".join(line.split())
        if not line:
            continue
        if line.startswith("*"):
            notes.append(line.lstrip("* "))
        elif match := _SECTION.match(line):
            section = match.group(1)
        else:
            items.append({"section": section, "text": line} if section else {"text": line})
    return {"items": items, "notes": notes}


def _spec_columns(table: Node) -> list[list[Node]]:
    """每個型號一欄；以 data-spec-row 的值而非出現順序對應欄位名稱。"""
    columns = []
    for parent in table.walk():
        cells = [
            c for c in parent.children if isinstance(c, Node) and "data-spec-row" in c.attrs
        ]
        if cells:
            rows = [int(c.attrs["data-spec-row"]) for c in cells]
            if rows != list(range(len(cells))):
                raise ValueError(f"規格列編號不連續：{rows}")
            columns.append(cells)
    return columns


def _meta(root: Node, name: str) -> str:
    for node in root.walk():
        if node.tag == "meta" and node.attrs.get("name") == name:
            return node.attrs["content"]
    raise ValueError(f"缺少 meta {name}")


def parse_spec(html: str) -> dict:
    root = parse_html(html)
    models = [n.text().strip() for n in root.find_all("product-title")]
    table = root.find_one("multiple-spec-content-wrapper")
    titles = table.find_all("multiple-title")
    columns = _spec_columns(table)

    if not models or len(models) != len(set(models)):
        raise ValueError(f"型號標題異常：{models}")
    if len(columns) != len(models):
        raise ValueError(f"{len(models)} 個型號，但有 {len(columns)} 欄規格")
    for model, column in zip(models, columns):
        if len(column) != len(titles):
            raise ValueError(f"{model} 有 {len(column)} 列，欄位名稱有 {len(titles)} 列")

    fields = []
    for row, title in enumerate(titles):
        label = title.text().strip()
        if label not in FIELDS:
            raise ValueError(f"未知的規格欄位：{label!r}，請更新 FIELDS")
        key, label_en = FIELDS[label]
        values = {m: parse_cell(col[row].text()) for m, col in zip(models, columns)}
        for model, value in values.items():
            if not value["items"]:
                raise ValueError(f"{model} 的 {label} 沒有內容")
        differs = len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1
        # 網站自己也標記了哪些列有差異，用來交叉驗證
        if differs != ("is-diff" in title.classes):
            raise ValueError(f"{label} 的差異判斷與網頁標記不一致")
        fields.append(
            {
                "key": key,
                "label_zh": label,
                "label_en": label_en,
                "differs": differs,
                "values": values,
            }
        )

    disclaimers = [
        line
        for item in root.find_all("gbt-cm-note-item")
        for raw in item.text().split("\n")
        if (line := " ".join(raw.split()).lstrip("* "))
    ]
    return {
        "product": PRODUCT,
        "source_url": _meta(root, "source-url"),
        "retrieved": _meta(root, "retrieved"),
        "models": models,
        "fields": fields,
        "disclaimers": disclaimers,
    }


def main() -> None:
    spec = parse_spec(SNAPSHOT.read_text(encoding="utf-8"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    diff = [f["label_zh"] for f in spec["fields"] if f["differs"]]
    print(f"{OUTPUT}: {len(spec['models'])} 個型號 × {len(spec['fields'])} 個欄位，有差異：{diff}")


if __name__ == "__main__":
    main()
