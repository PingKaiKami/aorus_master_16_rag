"""規格頁以外的官方資料：特色頁、支援頁、FAQ 與相容性列表。

衝突時以產品規格頁為準。特色頁多為宣傳文案，因此整理成精簡事實，並附原文佐證；
validate_facts 會確認佐證存在於快照中，而且文中的數字都有來源。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

SNAPSHOT = Path("data/snapshot/official.json")
SPEC = Path("data/processed/spec.json")
FACTS = Path("data/feature_facts.json")

# 提示詞中的來源標示。規格頁之外都要讓模型知道資料性質
SOURCE_LABELS = {
    "spec": "產品規格",
    "feature": "官方特色頁（數值以產品規格為準）",
    "support": "官方支援頁",
    "faq": "官方 FAQ（通用說明）",
    "compatibility": "官方相容性列表",
    "glossary": "技術名詞（非產品規格）",
}

_DRIVER_TITLES = {
    "音效": ("音效驅動程式", "audio driver 喇叭"),
    "藍芽": ("藍牙驅動程式", "bluetooth driver 藍牙"),
    "讀卡機": ("讀卡機驅動程式", "card reader driver"),
    "網路介面": ("有線網路驅動程式", "ethernet LAN driver"),
    "公用程式": ("鍵盤韌體", "keyboard firmware 更新"),
    "顯示介面": ("顯示卡驅動程式", "graphics GPU NVIDIA driver 顯卡驅動"),
    "無線網卡": ("Wi-Fi 驅動程式", "wifi wireless driver 無線網路"),
    "SATA RAID/AHCI": ("儲存控制器驅動程式", "Intel RST VMD 安裝 Windows 找不到硬碟"),
}


def support_notice() -> tuple[str, str]:
    """附在版本類回答之後的說明（中文、英文）。由程式附加，不依賴模型記得提醒。"""
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    date, model = snapshot["retrieved"], snapshot["support"]["model"].rsplit(" ", 1)[1]
    return (
        f"\n（版本資料取自 {model} 支援頁，截至 {date}；其他型號與最新版本請以官方支援頁為準。）",
        f"\n(Version data is from the {model} support page as of {date}. "
        "Check the official support page for other models and the latest versions.)",
    )


def _date(text: str) -> str:
    d = datetime.strptime(text, "%b %d, %Y")
    return f"{d.year} 年 {d.month} 月 {d.day} 日（{d:%b %Y}）"


def validate_facts(facts: list[dict], snapshot: dict) -> None:
    page = re.sub(r"\s", "", "\n".join(snapshot["features"]["lines"]))
    spec = SPEC.read_text(encoding="utf-8")
    for fact in facts:
        for quote in fact["evidence"]:
            if re.sub(r"\s", "", quote) not in page:
                raise ValueError(f"{fact['id']} 的佐證不在特色頁：{quote}")
        from_spec = fact.get("from_spec", [])
        if missing := [q for q in from_spec if q not in spec]:
            raise ValueError(f"{fact['id']} 標示來自規格頁，但找不到：{missing}")
        known = set(re.findall(r"\d+(?:\.\d+)*", " ".join(fact["evidence"] + from_spec)))
        if extra := set(re.findall(r"\d+(?:\.\d+)*", fact["text"])) - known:
            raise ValueError(f"{fact['id']} 有未附佐證的數字：{extra}")


def official_documents() -> list[dict]:
    """回傳 id、source、models、title、text、aliases；models 為 None 代表三個型號都適用。"""
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    validate_facts(facts, snapshot)
    asof = snapshot["retrieved"]
    docs = [
        {"id": f"feature:{f['id']}", "source": "feature", "models": None,
         "title": f"{f['zh']} {f['en']}", "text": f["text"], "aliases": f["aliases"]}
        for f in facts
    ]  # fmt: skip

    support = snapshot["support"]
    scope = f"資料日期 {asof}，取自 {support['model'].rsplit(' ', 1)[1]} 的支援頁；其他型號請在支援頁選擇型號確認。"
    bios = support["sections"]["BIOS"]
    docs.append({
        "id": "support:bios", "source": "support", "models": None, "title": "BIOS 版本與更新 BIOS",
        "text": "\n".join(
            [f"最新版本：{bios[0]['version']}，{_date(bios[0]['date'])}發布。"]
            + [f"較舊版本：{b['version']}，{_date(b['date'])}發布。" for b in bios[1:]]
            + [f"官方提醒：{support['notes'][0]}。", scope]
        ),
        "aliases": "BIOS 更新 升級 風險 最新版 韌體 update firmware EC",
    })  # fmt: skip
    for section, (title, aliases) in _DRIVER_TITLES.items():
        rows = support["sections"][section]
        lines, seen = [], set()
        for row in rows:  # 頁面依日期由新到舊排列
            state = "較舊版本" if row["name"] in seen else "最新版本"
            seen.add(row["name"])
            lines.append(f"{row['name']}：{row['version']}，{_date(row['date'])}發布（{state}）")
        docs.append({
            "id": f"support:{'storage' if '/' in section else aliases.split()[0].lower()}",
            "source": "support", "models": None, "title": title,
            "text": "\n".join([*lines, scope]), "aliases": f"驅動 最新版本 版本 下載 update {aliases}",
        })  # fmt: skip
    docs.append({
        "id": "support:download", "source": "support", "models": None, "title": "下載驅動程式與手冊 Downloads",
        "text": f"驅動程式、BIOS、公用程式與使用手冊可在官方支援頁下載：{support['url']}。請先選擇型號。",
        "aliases": "哪裡下載 驅動程式 手冊 說明書 官網 where download drivers manual support page",
    })  # fmt: skip

    faq = snapshot["faq_4327"]
    steps = [
        "原因：缺少儲存控制器驅動程式。",
        "1. 在官方支援頁的「SATA RAID/AHCI」分類下載驅動程式並解壓縮到 Windows 安裝隨身碟。",
        "2. 插入隨身碟，開機時按 F12 選擇該隨身碟，執行 Windows 安裝程序。",
        "3. 找不到磁碟機時點選「載入驅動程式」→「瀏覽」，選擇解壓縮的資料夾。",
        "4. 選定驅動程式後安裝；若不正確，重複上述步驟改選其他驅動程式。",
        "仍無法排除時，請聯繫技嘉客服中心。",
    ]
    original = re.sub(r"\s", "", "".join(faq["lines"]))
    for quote in ("SATARAID/AHCI", "按F12選擇Windows", "載入驅動程式", "瀏覽", "技嘉科技客服中心"):
        if quote not in original:
            raise ValueError(f"FAQ 4327 內容已改變，找不到：{quote}")
    docs.append({
        "id": "faq:install_windows", "source": "faq", "models": None,
        "title": "安裝 Windows 時找不到硬碟 Drive not found during Windows setup",
        "text": "\n".join(steps), "aliases": "重灌 安裝 Windows 找不到磁碟機 硬碟 開機 按鍵 F12 boot menu reinstall VMD RST",
    })  # fmt: skip

    lines = snapshot["compatibility"]["lines"]
    heads = [i for i, line in enumerate(lines) if line == "品牌 型號 規格"]
    end = next(i for i, line in enumerate(lines) if line.startswith("AORUS MASTER 16 BZH"))
    advice = "\n".join(re.sub(r"^\d\. ", "", line) for line in lines if re.match(r"^\d\. ", line))
    for key, title, rows, aliases in (
        ("ssd", "官方測試相容的 SSD Compatible SSDs", lines[heads[0] + 1 : heads[1]],
         "硬碟 固態硬碟 相容 清單 列表 型號 M.2 NVMe Gen5 Gen4 Kingston 金士頓 Phison 群聯 加裝 storage list"),
        ("memory", "官方測試相容的記憶體 Compatible memory", lines[heads[1] + 1 : end],
         "RAM 相容 清單 列表 型號 DDR5 5600 Crucial Micron 美光 Samsung 三星 16GB 32GB 混用 不同品牌 加裝 memory list"),
    ):  # fmt: skip
        docs.append({
            "id": f"compatibility:{key}", "source": "compatibility", "models": None, "title": title,
            "text": "\n".join([*rows, f"官方建議：{advice}", "未列入清單不代表不相容，只代表不在官方測試清單中。"]),
            "aliases": aliases,
        })  # fmt: skip
    return docs
