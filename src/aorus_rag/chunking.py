"""把結構化規格切成檢索用的 chunk。

以「一個規格欄位」為一塊，而不是固定字數：每個欄位本身就是完整的答案單位，
固定字數會把欄位名稱和數值切開。三個型號內容相同的欄位合併成一塊並標註適用型號，
避免檢索結果被三份重複內容占滿。
另有每個型號一塊完整規格總覽，回答「介紹 BYH」這類需要所有欄位的問題。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from aorus_rag.official import SOURCE_LABELS, official_documents

SPEC = Path("data/processed/spec.json")
GLOSSARY = Path("data/glossary.json")

# 只用於檢索，不會放進給模型的內容，因此不會變成答案的依據
ALIASES = {
    "os": "Windows 系統 OS 家用版 專業版 開機",
    "cpu": "處理器 CPU processor Intel Core Ultra 核心 執行緒 快取 時脈 cores threads cache clock",
    "gpu": "顯示卡 顯卡 獨顯 繪圖 GPU graphics card VRAM 顯存 顯示記憶體 功耗 瓦數 TGP 時脈 RTX GeForce",
    "display": "螢幕 面板 屏幕 screen panel monitor 解析度 resolution 更新率 refresh rate 亮度 brightness nits 色域 DCI-P3 對比 contrast 反應時間 尺寸 吋 inch",
    "memory": "RAM 記憶體 記憶體容量 插槽 擴充 升級 upgrade slots SO-DIMM 最大支援",
    "storage": "硬碟 固態硬碟 SSD M.2 儲存空間 容量 storage capacity drive 插槽 擴充 保固 warranty",
    "keyboard": "鍵盤 背光 鍵程 按鍵 key travel backlight RGB N-Key",
    "ports": "連接埠 接口 插孔 接頭 I/O ports USB Type-A Type-C HDMI Thunderbolt RJ-45 網路孔 讀卡機 記憶卡 card reader 耳機孔 headphone jack 外接螢幕 左側 右側",
    "audio": "喇叭 揚聲器 音響 speakers sound 麥克風 Dolby Atmos 杜比全景聲",
    "communications": "無線網路 WiFi 網路 藍牙 Bluetooth 有線網路 LAN ethernet wireless network",
    "webcam": "鏡頭 視訊 攝影機 camera 人臉辨識 臉部辨識 登入 face recognition Windows Hello IR 紅外線",
    "security": "TPM 安全晶片 加密 security chip PTT",
    "battery": "電池容量 Wh 瓦時 battery capacity",
    "adapter": "變壓器 充電器 電源供應器 瓦數 charger power supply brick",
    "dimensions": "尺寸 大小 長寬高 厚度 多厚 size thickness width depth",
    "weight": "重量 多重 公斤 幾公斤 輕 kg weigh heavy",
    "color": "顏色 外觀顏色 配色 colour",
}


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str  # 見 official.SOURCE_LABELS
    product: str  # 適用產品，檢索階段據此排除非允許的資料
    models: tuple[str, ...]  # 適用型號；名詞說明為空
    title: str
    text: str
    aliases: str = ""
    # 只以標題與別名檢索、不比對內容。總覽塊包含所有欄位的字詞，比對內容會搶走單一欄位問題的名額
    index_content: bool = True

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.aliases}" + (f"\n{self.text}" if self.index_content else "")

    @property
    def context(self) -> str:
        """放進提示詞的內容，標明來源與適用型號。"""
        scope = f"｜適用型號：{'、'.join(self.models)}" if self.source == "spec" else ""
        return f"【{SOURCE_LABELS.get(self.source, self.source)}｜{self.title}{scope}】\n{self.text}"


def _short(model: str) -> str:
    return model.rsplit(" ", 1)[1]


# 原網頁只寫「24GB GDDR7」，沒有說明這是什麼；加上標籤避免模型和系統記憶體搞混
_GPU_LABELS = [
    (re.compile(r"^\d+GB GDDR"), "顯示記憶體 VRAM"),
    (re.compile(r"^\d+W Maximum"), "最大功耗"),
]

# 人工確認過官方資料（規格頁、特色頁、支援頁）都沒有寫的常見項目。讓「沒有資料」也能被檢索到，而不是只靠模型自行判斷
NOT_LISTED = (
    "價格", "電池續航時數", "完全充滿電所需時間", "保固年限", "上市或發布日期", "機身材質", "指紋辨識", "觸控螢幕",
    "螢幕霧面或亮面", "數字鍵盤", "鍵盤是否為機械式", "風扇噪音分貝數", "處理器的官方 TDP",
    "出廠預裝的記憶體與儲存容量", "鏡頭遮蓋", "隨附配件", "遊戲或效能測試成績",
)  # fmt: skip


# 把分散在連接埠、通訊、記憶體、儲存裝置的規格整理成「要接什麼、用哪個孔」。
# 規格內容有測試確保與 spec.json 一致
CONNECTIVITY = """外接螢幕：可使用左側 HDMI 2.1、左側 Type-C（Thunderbolt 5，DisplayPort 2.1）或右側 Type-C（Thunderbolt 4，DisplayPort 1.4）。
USB 配件（滑鼠、鍵盤、隨身碟、外接硬碟、印表機、手機傳輸線）：左右兩側各有一個 Type-A（USB3.2 Gen2）與一個 Type-C。
Thunderbolt 擴充座：使用左側 Thunderbolt 5 或右側 Thunderbolt 4。
無線配件（耳機、滑鼠、手把）：Bluetooth v5.4。有線耳機：右側音源孔。
內部擴充：2 個 SO-DIMM 插槽（DDR5）；1 個 PCIe Gen5 與 1 個 PCIe Gen4x4 的 M.2 插槽。
不限定品牌，配件符合上述介面標準時一般可以使用；除了官方的 SSD 與記憶體相容性列表，沒有其他品牌配件的測試結果。"""


def _label(key: str, text: str, single: bool) -> str:
    if key == "gpu":
        return next((f"{label}：{text}" for p, label in _GPU_LABELS if p.match(text)), text)
    if key == "memory":
        return f"系統記憶體 RAM：{text}"
    names = {"weight": "重量", "battery": "電池", "adapter": "變壓器", "dimensions": "長 x 寬 x 厚度", "color": "顏色"}
    return f"{names[key]}：{text}" if single and key in names else text


def _cell_text(key: str, value: dict) -> str:
    """註記一併保留：例如「2x SO-DIMM sockets」在原網頁中就是寫在註記裡。"""
    lines, section = [], None
    for item in value["items"]:
        if item.get("section") != section:
            section = item["section"]
            lines.append({"Left Side": "左側 Left Side：", "Right Side": "右側 Right Side："}[section])
        lines.append(_label(key, item["text"], len(value["items"]) == 1))
    return "\n".join(lines + [f"註：{n}" for n in value["notes"]])


OVERVIEW_ALIASES = (
    "介紹 簡介 介紹一下 產品介紹 這台筆電 總覽 一覽 完整規格 全部規格 規格表 配備 配置 有哪些規格 "
    "overview introduction introduce tell me about this laptop full specifications spec sheet all specs features"
)


def _overview_chunks(spec: dict, product: str) -> list[Chunk]:
    """每個型號一塊完整規格，回答「介紹 BYH」這類需要十幾個欄位的問題。

    一般檢索只取前幾塊，單欄位的 chunk 湊不齊全部規格，模型會把沒拿到的欄位說成沒有提供。
    內容由 spec.json 自動產生，與單欄位 chunk 同源。註記只保留含數字的規格事實（例如「2x SO-DIMM」），
    「數值可能因情境而異」這類說明省略以節省篇幅。
    """
    chunks = []
    for model in spec["models"]:
        short = _short(model)
        lines = []
        for field in spec["fields"]:
            value, items, section = field["values"][model], [], None
            for item in value["items"]:
                text = _label(field["key"], item["text"], False)
                if item.get("section") != section:
                    section = item["section"]
                    text = {"Left Side": "左側 ", "Right Side": "右側 "}[section] + text
                items.append(text)
            items += [n for n in value["notes"] if re.search(r"\d", n)]
            lines.append(f"{field['label_zh']}：" + "；".join(items))
        chunks.append(
            Chunk(
                id=f"spec:overview-{short.lower()}",
                source="spec",
                product=product,
                models=(short,),
                # 標題不放型號：型號由 models 篩選，寫進標題會讓「BYH 的螢幕規格」也優先命中總覽
                title="完整規格總覽 Full specifications",
                text="\n".join(lines),
                aliases=OVERVIEW_ALIASES,
                index_content=False,
            )
        )
    return chunks


def build_chunks(
    spec: dict, glossary: list[dict], official: list[dict] | None = None
) -> list[Chunk]:
    product = spec["product"]
    all_models = tuple(_short(m) for m in spec["models"])
    chunks = []
    for field in spec["fields"]:
        groups: dict[str, list[str]] = {}
        for model, value in field["values"].items():
            groups.setdefault(_cell_text(field["key"], value), []).append(_short(model))
        for text, models in groups.items():
            suffix = "" if len(groups) == 1 else "-" + "-".join(models).lower()
            chunks.append(
                Chunk(
                    id=f"spec:{field['key']}{suffix}",
                    source="spec",
                    product=product,
                    models=tuple(models),
                    title=f"{field['label_zh']} {field['label_en']}",
                    text=text,
                    aliases=ALIASES[field["key"]],
                )
            )

    # 由解析結果自動產生的型號差異，回答「三個型號差在哪」
    lines = [f"{product} 有 {len(all_models)} 個型號：{'、'.join(all_models)}。"]
    for field in spec["fields"]:
        if field["differs"]:
            lines.append(f"{field['label_zh']}不同：")
            for model, value in field["values"].items():
                lines.append(f"- {_short(model)}：" + "，".join(_label(field["key"], i["text"], False) for i in value["items"]))
    # 只列欄位名稱、不列數值；措辭要讓模型知道數值在各欄位資料裡，而不是官方沒有提供
    lines.append(
        f"以下規格 {len(all_models)} 個型號完全相同（數值見各規格欄位的資料）："
        + "、".join(f["label_zh"] for f in spec["fields"] if not f["differs"])
        + "。"
    )
    chunks.append(
        Chunk(
            id="spec:models",
            source="spec",
            product=product,
            models=all_models,
            title="型號比較 Model comparison",
            text="\n".join(lines),
            aliases="差異 差別 不同 比較 哪一款 三款 三個型號 版本 difference between models compare versions variants",
        )
    )
    chunks += _overview_chunks(spec, product)
    chunks.append(
        Chunk(
            id="spec:not_listed",
            source="spec",
            product=product,
            models=all_models,
            title="官方資料未提供的項目 Not specified",
            text="官方資料沒有提供以下資訊：" + "、".join(NOT_LISTED) + "。",
            aliases="多少錢 售價 price cost 用幾小時 battery life hours warranty release date material "
            "aluminum fingerprint touchscreen glossy matte numpad mechanical fan noise decibel "
            "accessories included benchmark fps 貴不貴 幾年 包裝內容 送什麼",
        )
    )
    chunks.append(
        Chunk(
            id="spec:connectivity",
            source="spec",
            product=product,
            models=all_models,
            title="連接與擴充 Connecting accessories",
            text=CONNECTIVITY,
            aliases="可以接嗎 能不能用 相容嗎 外接 連接 配對 compatible connect work with external monitor "
            "mouse dock headphones controller phone printer third-party SSD RAM brand",
        )
    )
    for term in glossary:
        chunks.append(
            Chunk(
                id=f"glossary:{term['id']}",
                source="glossary",
                product=product,
                models=(),
                title=term["zh"] if term["zh"] == term["en"] else f"{term['zh']} {term['en']}",
                text=term["text"],
                aliases="是什麼 什麼是 意思 what is 說明 " + term["aliases"],
            )
        )
    for doc in official or []:
        chunks.append(Chunk(product=product, **{**doc, "models": doc["models"] or ()}))
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("chunk id 重複")
    return chunks


def load_chunks() -> list[Chunk]:
    return build_chunks(
        json.loads(SPEC.read_text(encoding="utf-8")),
        json.loads(GLOSSARY.read_text(encoding="utf-8")),
        official_documents(),
    )
