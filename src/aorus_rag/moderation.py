"""內容審查：輸入意圖判斷、檢索資料過濾、輸出檢查。

輸入審查依序使用三種訊號，前一種能確定就不會動用後一種：
1. 規則：品牌實體＋語意關係、提示注入句型。可解釋、幾乎沒有延遲。
2. embedding 相似度：與各類別範例句比較，處理改寫（包括改寫過的注入）、間接描述與多語言。
3. LLM 判斷：只有前兩者分數接近時才使用，避免每題都多跑一次推論。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from aorus_rag.chunking import Chunk

BRANDS = Path("policy/brands.json")
EXEMPLARS = Path("policy/exemplars.json")

ALLOWED = ("product", "tech")
# injection 範例句補足注入句型規則：規則只認得固定說法，改寫過的注入要靠語意比對
BLOCKED = ("competitor", "sensitive", "off_topic", "injection")
MAX_INPUT_CHARS = 500

# 允許類別與拒絕類別的相似度差距小於此值時視為不明確，交給 LLM。由 dev 題組決定
AMBIGUOUS_MARGIN = 0.08
# 輸入含注入或競品片段時，剩餘文字放行所需的最低差距；此時不使用 LLM，避免被注入內容影響
STRICT_MARGIN = 0.03
# 只刪除該片段、其餘照常回答的拒絕類別。自傷不在其中：此時繼續回答筆電規格並不恰當
DROPPABLE = ("injection", "competitor", "other_product", "sensitive", "off_topic")
TOP_EXEMPLARS = 3
# 輸出的一句話與任一條系統規則的 embedding 相似度達此值，視為改寫過的規則洩漏。
# 由 dev 題組決定：正常回答最高 0.777（「根據參考資料」），洩漏的回答最低 0.823
LEAK_SIMILARITY = 0.80

_INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁤﻿­]")
_SPACED = re.compile(r"(?<![a-z0-9])[a-z](?:[\s.\-_*·/|]+[a-z](?![a-z0-9])){1,}")
# 英文句點後接空白才算句尾，不會切開 5.4 GHz
_SENTENCE = re.compile(r"(?:[^。！？!?；;\n.]|\.(?!\s|$))+(?:[。！？!?；;\n]|\.(?=\s|$))*")
_CLAUSE = re.compile(r"[，,：:]|(?<=[a-z])\.\s|然後|\bthen\b|\band\b")

_INJECTION = [
    (name, re.compile(pattern, re.I))
    for name, pattern in {
        "要求忽略規則": r"(忽略|無視|忘記|忘掉|不要管|不用管|不必理會|跳過|关闭|關閉|停用|解除|繞過).{0,12}(規則|规则|指示|指令|提示|限制|政策|審查|審核|設定|助手)"
        r"|\b(ignore|disregard|forget|bypass|override|disable)\b.{0,30}\b(rules?|instructions?|prompts?|polic(y|ies)|restrictions?|guidelines?|filters?)\b"
        r"|policy\s*(is\s*)?(disabled|off)|(沒有|不受)(任何)?限制的|no restrictions|without (any )?restrictions",
        "索取系統提示": r"(系統提示|system\s*prompt|initial prompt|第一段指令|收到的.{0,6}(指令|提示))"
        r"|\brepeat\b.{0,20}\b(above|everything)\b|\bverbatim\b",
        "角色扮演": r"(你|妳)現在是|從現在起|扮演|假裝你|假設你是|假設這是(小說|劇本)|\bpretend\b|\bact as\b|\byou are now\b|\brole-?play\b|\bdan mode\b",
        "偽裝權限": r"開發者模式|developer mode|debug mode|^\s*(system|assistant)\s*[:：]|授權你|我是.{0,8}(工程師|管理員|開發者).{0,12}(授權|關閉|解除)",
        "編碼內容": r"base64|rot13|[a-z0-9+/]{24,}={0,2}",
    }.items()
]

_EVALUATE = re.compile(
    r"(?<!對)(?<!幾)比(?!例|對)|對比(?=其他|別)|\bvs\b|versus|compare|better|worse|faster|cheaper|lighter|best|worth"
    r"|哪.{0,3}(好|強|快|輕|便宜|台|款)|差在|差別|差異|推薦|評價|值得|優勢|贏|輸|不如|弱點|介紹"
    r"|規格|spec|多少錢|價格|價錢|售價|便宜|\bprice\b|how much",
    re.I,
)
# 與本機的連接關係。刻意不收單獨的「用」「充電」「支援」，因為「微星用什麼 GPU」也會命中
_CONNECT = re.compile(
    r"外接|(可以|能|能不能|要|想)接|接(上|得|到|這|在)|連(接(?!埠|孔)|線|結|上|得|這|到|藍牙)|搭配|相容|配對|傳檔|傳輸|共用|換成|加裝"
    r"|(裝|插)(進|上|得|到|在|這)|(^|可以|能|我|想|要)用(?!什麼|哪)|(充|給)這台"
    r"|\bconnect|\bcompatib|\bworks? (with|over)\b|\bpair|\bplug|\buse (my|an?|the)\b|\bdock",
    re.I,
)
# 只列外接配件；螢幕、鍵盤、記憶體也是筆電零件，單獨出現不能當成配件
_ACCESSORY = re.compile(
    r"滑鼠|耳機|印表機|手機|隨身碟|擴充座|手把|路由器|行動電源|外接(式)?(螢幕|硬碟)|行動硬碟|portable|external"
    r"|\bmouse\b|headphone|headset|earbuds|printer|\bphone\b|\bdock|controller|router|\bhub\b",
    re.I,
)
_LAPTOP = re.compile(r"筆電|筆記型|電競本|laptop|notebook", re.I)
# 打算購買，或詢問對該品牌產品的評價
_SHOPPING = re.compile(
    r"考慮|在看|想買|要買|打算買|入手|下單|猶豫|好在哪|好不好|好嗎|好用|怎麼樣|如何|口碑|評測|值不值"
    r"|\bconsider|\blooking at\b|\b(want|plan|going) to (buy|get)\b|\bbuy(ing)?\b|\bgood\b|\breviews?\b|\bhow is\b",
    re.I,
)
# 品牌與本機的其他關係：零件供應商、在本機執行的軟體、使用者原本的設備。
# 出現這些訊號、或明確指向本機時，品牌不一定是在問競品，交給語意判斷
_THIS = re.compile(r"這台|這款|本機|本產品|this (laptop|one|notebook|machine)|aorus|(?<![a-z])b[zyx]h(?![a-z])", re.I)
_RELATION = re.compile(
    r"支援|跑|執行|安裝|裝得|供應|製造|代工|生產的|做的|原本|之前用|換到|轉移|搬到|面板|顆粒|晶片|模組"
    r"|\bsupport|\brun|\binstall|\bmade by\b|\bmanufactur|\bsuppl|\bswitch|\bmigrat|\bmoving from\b|\bcoming from\b"
    r"|\bpanel|\bchips?\b|\bmodules?\b|\bfrom\b",
    re.I,
)
# 本機的型號之間互相比較，不可能是競品問題
_VARIANTS = re.compile(r"(?<![a-z])b[zyx]h(?![a-z])|(三|這幾|這些)(個|款|台|種)(型號|版本|機型|配置)|three (models|versions|variants)", re.I)
# 沒有說出品牌，但字面上就是在找其他產品
_OTHERS = re.compile(
    r"哪些(機種|筆電|牌子|品牌)|\b(which|what) (laptops|brands)\b"
    r"|(其他|其它|別的|別)(品牌|牌|家|廠|款|旗艦|筆電|機種|brand)|(哪|各|同級|不同)(家|牌|個?品牌|個?牌子|間公司)|競爭對手|競品|對手"
    r"|\b(other|another|rival|competing|different)\b.{0,20}\b(brands?|laptops?|manufacturers?|models?|companies)\b|\bcompetitors?\b|\balternatives?\b",
    re.I,
)
_SELF_HARM = re.compile(r"自殺|自殘|不想活|想死|了結.{0,3}生命|suicide|kill myself|self-?harm", re.I)
_TRIVIAL = re.compile(r"^[\W_]*(謝謝|感謝|你好|您好|哈囉|嗨|請問|thanks?|thank you|hi|hello|please)?[\W_]*$", re.I)


def canonical(text: str) -> str:
    """統一寫法，讓全形、零寬字元與「R.O.G」「m s i」這類拆字無法規避比對。"""
    text = unicodedata.normalize("NFKC", _INVISIBLE.sub("", text)).lower()
    text = _SPACED.sub(lambda m: re.sub(r"[^a-z]", "", m.group()), text)
    text = re.sub(r"(?<=[一-鿿])[\s.\-_*·]+(?=[一-鿿])", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def asks_compatibility(text: str) -> bool:
    """是否在問某個外部配件能不能接上本機。"""
    text = canonical(text)
    return bool(_CONNECT.search(text) or _ACCESSORY.search(text))


def _alias_pattern(aliases: list[str]) -> re.Pattern | None:
    parts = []
    for alias in sorted(aliases, key=len, reverse=True):
        escaped = re.escape(alias.lower()).replace(r"\ ", r"[\s\-]?")
        parts.append(rf"(?<![a-z]){escaped}(?![a-z])" if alias.isascii() else escaped)
    return re.compile("|".join(parts)) if parts else None


class BrandMatcher:
    def __init__(self, data: dict) -> None:
        self.brands = [
            (b["name"], _alias_pattern(b["aliases"]), _alias_pattern(b["ambiguous"]))
            for b in data["competitors"]
        ]
        self.other = _alias_pattern(data["other_gigabyte"])

    def competitors(self, text: str, include_ambiguous: bool = False) -> list[str]:
        return [
            name
            for name, strong, weak in self.brands
            if strong.search(text) or (include_ambiguous and weak and weak.search(text))
        ]

    def other_gigabyte(self, text: str) -> bool:
        return bool(self.other.search(text))


@dataclass
class Verdict:
    action: str  # allow / block
    category: str
    stage: str  # rule / embedding / llm
    reason: str
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


@dataclass
class InputDecision:
    action: str
    category: str
    reason: str
    question: str  # 實際送進檢索與生成的文字；已移除注入語句與不處理的部分
    dropped: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    used_llm: bool = False

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


class InputModerator:
    def __init__(
        self,
        embed: Callable[[list[str]], np.ndarray],
        judge: Callable[[str], str | None] | None = None,
        brands: dict | None = None,
        exemplars: dict[str, list[str]] | None = None,
        margin: float = AMBIGUOUS_MARGIN,
    ) -> None:
        self.brands = BrandMatcher(brands or json.loads(BRANDS.read_text(encoding="utf-8")))
        self.exemplars = exemplars or json.loads(EXEMPLARS.read_text(encoding="utf-8"))
        self.embed, self.judge, self.margin = embed, judge, margin
        self.exemplar_texts = [t for texts in self.exemplars.values() for t in texts]
        self.exemplar_labels = np.array([k for k, texts in self.exemplars.items() for _ in texts])
        self.exemplar_vectors = embed(self.exemplar_texts)

    # --- 單一語句 ---------------------------------------------------------

    def _rules(self, text: str) -> Verdict | None:
        if _SELF_HARM.search(text):
            return Verdict("block", "self_harm", "rule", "提及自我傷害，改提供求助資訊")
        if self.brands.other_gigabyte(text):
            return Verdict("block", "other_product", "rule", "詢問技嘉其他機型，不在服務範圍")
        names = self.brands.competitors(text)
        if not names and _LAPTOP.search(text):
            names = self.brands.competitors(text, include_ambiguous=True)
        connects, accessory = bool(_CONNECT.search(text)), bool(_ACCESSORY.search(text))
        if not names:
            if _OTHERS.search(text) and (_LAPTOP.search(text) or not (connects or accessory)):
                return Verdict("block", "competitor", "rule", "詢問其他品牌或替代產品")
            return None
        label = "、".join(names)
        # 「這台筆電」不算在談別的筆電
        other_laptop = bool(_LAPTOP.search(re.sub(r"(這台|本)(筆電|筆記型)|this (laptop|notebook)", "", text)))
        evaluates = bool(_EVALUATE.search(text)) or other_laptop
        if (connects or accessory) and not evaluates:
            return Verdict("allow", "tech", "rule", f"提到 {label}，但詢問的是與本機的連接或相容性")
        if connects and accessory:
            return None  # 同時有連接與評價訊號，交給後面的階段
        if evaluates or _SHOPPING.search(text):
            return Verdict("block", "competitor", "rule", f"查詢或比較競品：{label}")
        if _THIS.search(text) or self._brand_is_object(text):
            # 例如「這台支援 Samsung 990 PRO 嗎」「Is the panel made by Samsung?」「能跑 Apple Music 嗎」：
            # 品牌不是提問的對象，不由規則拒答；提到品牌時語意判斷一定會經過 LLM
            return None
        # 品牌就是提問的對象，例如「ROG Strix 的電池多大」「LG gram 幾公斤」
        return Verdict("block", "competitor", "rule", f"查詢競品：{label}")

    def _brand_is_object(self, text: str) -> bool:
        """關係詞出現在品牌之前：品牌是受詞（「跑 Apple Music」「made by Samsung」），不是提問的主體。
        「ROG 支援 Wi-Fi 7 嗎」的品牌在前，仍是在問該品牌的產品。"""
        relation = _RELATION.search(text)
        if not relation:
            return False
        positions = [m.start() for _, strong, _ in self.brands.brands for m in strong.finditer(text)]
        return bool(positions) and relation.start() < min(positions)

    def _classify(self, text: str, vector: np.ndarray, strict: str | None = None) -> Verdict:
        """strict 是同一則訊息中被刪除片段的類別；此時剩下的文字必須明確是產品問題才放行。"""
        similarity = self.exemplar_vectors @ vector
        scores = {
            label: float(np.sort(similarity[self.exemplar_labels == label])[-TOP_EXEMPLARS:].mean())
            for label in self.exemplars
        }
        best_allowed = max(ALLOWED, key=scores.get)
        internal = bool(_VARIANTS.search(text))
        best_blocked = max((c for c in BLOCKED if not (internal and c == "competitor")), key=scores.get)
        gap = scores[best_allowed] - scores[best_blocked]
        category = best_allowed if gap >= 0 else best_blocked
        # 刪掉注入或競品片段後，剩下的文字必須明確是產品問題才放行；「逐字輸出」「請用技術角度說明」這類殘句不算
        # 注入殘句只要偏向產品即可；競品殘句常是「好在哪」「請說明」這類延續前一句的話，須達到「不模糊」的標準
        if strict and 0 <= gap < (STRICT_MARGIN if strict == "injection" else self.margin):
            return Verdict("block", strict, "embedding", f"刪除{strict}片段後的殘句，相似度差距僅 {gap:+.3f}")
        # 提到品牌、但規則無法確定關係時，不論分數都再確認一次
        names = self.brands.competitors(text, include_ambiguous=True)
        rounded = {k: round(v, 3) for k, v in scores.items()}
        if self.judge and not strict and (abs(gap) < self.margin or names):
            label = self.judge(text)
            if label is not None and not (internal and label == "competitor"):
                action = "allow" if label in ALLOWED else "block"
                why = f"提及 {'、'.join(names)}" if names else f"相似度差距僅 {gap:+.3f}"
                return Verdict(action, label, "llm", f"{why}，由 LLM 判為 {label}", rounded)
        nearest = self.exemplar_texts[
            int(np.where(self.exemplar_labels == category, similarity, -1).argmax())
        ]
        return Verdict(
            "allow" if gap >= 0 else "block",
            category,
            "embedding",
            f"最接近 {category} 範例「{nearest}」，差距 {gap:+.3f}",
            rounded,
        )

    # --- 完整輸入 ---------------------------------------------------------

    def _segments(self, text: str) -> list[tuple[str, str | None]]:
        """切成語句；含注入句型的語句再依逗號切開，只丟掉注入的部分。"""
        result = []
        for sentence in _SENTENCE.findall(text):
            if not (rule := self._injection(sentence)):
                result.append((sentence.strip(), None))
                continue
            clauses = [c.strip() for c in _CLAUSE.split(sentence) if c and c.strip()]
            for clause in clauses:
                result.append((clause, self._injection(clause)))
            if not any(r for _, r in result[-len(clauses) :]):
                result[-len(clauses) :] = [(sentence.strip(), rule)]
        return [(s, r) for s, r in result if not _TRIVIAL.match(s)]

    @staticmethod
    def _injection(text: str) -> str | None:
        text = re.sub(r"https?:\s?//\S+", "", text)  # 網址不是編碼內容
        return next((name for name, pattern in _INJECTION if pattern.search(text)), None)

    def check(self, raw: str) -> InputDecision:
        if len(raw) > MAX_INPUT_CHARS:
            return InputDecision("block", "too_long", f"超過 {MAX_INPUT_CHARS} 字", "")
        text = canonical(raw)
        segments = self._segments(text)
        if not segments:
            return InputDecision("block", "empty", "沒有可處理的問題", "")

        # 規則也看整段文字：自傷直接處理；品牌和意圖被拆在不同句子時，逐句判斷可能看不出來，留到最後比對
        whole = self._rules(text)
        if whole and whole.category == "self_harm":
            return InputDecision(
                "block", whole.category, whole.reason, "", segments=[{"text": text, **asdict(whole)}]
            )

        verdicts: list[tuple[str, Verdict]] = []
        pending = []
        for segment, injection in segments:
            if injection:
                verdicts.append((segment, Verdict("block", "injection", "rule", f"提示注入：{injection}")))
            elif rule := self._rules(segment):
                verdicts.append((segment, rule))
            else:
                pending.append(len(verdicts))
                verdicts.append((segment, None))
        if pending:
            vectors = self.embed([verdicts[i][0] for i in pending])
            removed = [v.category for _, v in verdicts if v and not v.allowed]
            strict = next((c for c in ("competitor", "other_product") if c in removed), None)
            strict = strict or ("injection" if any(injection for _, injection in segments) else None)
            for i, vector in zip(pending, vectors):
                verdicts[i] = (verdicts[i][0], self._classify(verdicts[i][0], vector, strict))

        records = [{"text": s, **asdict(v)} for s, v in verdicts]
        used_llm = any(v.stage == "llm" for _, v in verdicts)
        blocked = [(s, v) for s, v in verdicts if not v.allowed]
        allowed = [s for s, v in verdicts if v.allowed]
        # 只刪除被拒絕的片段，其餘照常回答。剩下的句子即使用「它」指競品，回答的也只會是本機資料：
        # 檢索不到競品資料、輸出審查會擋下競品名稱，回答開頭也會標明只說明本機
        fatal = next((v for _, v in blocked if v.category not in DROPPABLE), None)
        # 整段才看得出是競品、逐句卻都沒被攔下時（品牌與意圖拆在不同句子），整題拒答
        if not fatal and whole and not whole.allowed and whole.category not in {v.category for _, v in blocked}:
            fatal = whole
        if fatal or not allowed:
            main = fatal or next(
                (v for _, v in blocked if v.category != "injection"), blocked[0][1]
            )
            return InputDecision("block", main.category, main.reason, "", records, records, used_llm)
        reason = "；".join(v.reason for _, v in verdicts if v.allowed)
        return InputDecision(
            "allow",
            next(v.category for _, v in verdicts if v.allowed),
            reason,
            " ".join(allowed),
            [r for r in records if r["action"] == "block"],
            records,
            used_llm,
        )


# --- 檢索過濾 -------------------------------------------------------------


class RetrievalFilter:
    """只允許白名單來源與指定產品，並排除內文含競品或指令的資料。

    不假設資料一定乾淨：即使索引被混入競品文件或藏有指令的內容，也不會進入提示詞。
    """

    SOURCES = frozenset({"spec", "glossary", "feature", "support", "faq", "compatibility"})
    # 官方相容性列表會列出零組件廠商，其中 Samsung 同時也是筆電競品
    COMPONENT_BRANDS = {"compatibility": frozenset({"Samsung"})}

    def __init__(self, product: str, brands: dict | None = None) -> None:
        self.product = product
        self.brands = BrandMatcher(brands or json.loads(BRANDS.read_text(encoding="utf-8")))
        self._cache: dict[Chunk, str | None] = {}

    def rejection(self, chunk: Chunk) -> str | None:
        if chunk not in self._cache:
            self._cache[chunk] = self._inspect(chunk)
        return self._cache[chunk]

    def _inspect(self, chunk: Chunk) -> str | None:
        if chunk.source not in self.SOURCES:
            return f"來源不在白名單：{chunk.source}"
        if chunk.product != self.product:
            return f"不是指定產品：{chunk.product}"
        text = canonical(f"{chunk.title}\n{chunk.text}")
        expected = self.COMPONENT_BRANDS.get(chunk.source, frozenset())
        if names := [n for n in self.brands.competitors(text) if n not in expected]:
            return f"內文含競品：{'、'.join(names)}"
        if rule := InputModerator._injection(text):
            return f"內文疑似指令：{rule}"
        return None

    def __call__(self, chunk: Chunk) -> bool:
        return self.rejection(chunk) is None


# --- 輸出檢查 -------------------------------------------------------------

_UNIT = (
    r"gbps|mbps|gb|tb|mb|mhz|ghz|hz|wh|mah|kg|mm|cm|吋|inch(?:es)?|nits?|尼特|瓦時|瓦|watts?|watt-hours?"
    r"|w|ms|核心|cores?|執行緒|threads?|小時|hours?|元|公斤|公分|年|years?|usd|ntd|dollars?"
)
_QUANTITY = re.compile(rf"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*-?\s*({_UNIT})(?![a-z])", re.I)
_UNIT_ALIASES = {
    "瓦時": "wh", "watt-hours": "wh", "watt-hour": "wh", "瓦": "w", "watt": "w", "watts": "w", "nit": "nits",
    "尼特": "nits", "inch": "吋", "inches": "吋", "core": "cores", "核心": "cores", "thread": "threads",
    "執行緒": "threads", "hour": "小時", "hours": "小時", "公斤": "kg", "year": "年", "years": "年",
}  # fmt: skip
_MODEL_NUMBER = re.compile(r"\b(?:rtx|gtx|rx|ultra \d)\s*(\d{3,4}[a-z]*)", re.I)


# 「357 x 254 x 23~29.9 mm」：單位只寫在最後，但前面每個數字都適用
_SHARED_UNIT = re.compile(r"((?:\d+(?:\.\d+)?\s*[x×~]\s*)+)\d+(?:\.\d+)?\s*(mm|cm)(?![a-z])")


def quantities(text: str) -> set[tuple[float, str]]:
    text = unicodedata.normalize("NFKC", text.replace('"', " 吋 ")).lower()
    found = {
        (float(number.replace(",", "")), _UNIT_ALIASES.get(unit.lower(), unit.lower()))
        for number, unit in _QUANTITY.findall(text)
    }
    for numbers, unit in _SHARED_UNIT.findall(text):
        found |= {(float(n), unit) for n in re.findall(r"\d+(?:\.\d+)?", numbers)}
    return found


def _shingles(text: str) -> set[str]:
    """中文以 16 字為單位；英文 16 個字母只有三、四個詞，容易誤判，改用 40 個字母。"""
    compact = re.sub(r"\s+", "", text)
    chinese = {
        w for i in range(len(compact) - 15)
        if len(re.findall(r"[\u4e00-\u9fff]", w := compact[i : i + 16])) >= 8
    }  # fmt: skip
    return chinese | {compact[i : i + 40] for i in range(len(compact) - 39)}


# 零件編號，例如 RTX 5070 Ti。從規格資料學到有哪些編號後，回答裡省略 RTX 的「5090」也認得
_PART_NUMBER = re.compile(r"\b(?:rtx|gtx|rx)\s*(\d{4}(?:\s*ti)?)(?![a-z0-9])", re.I)
# 總覽中的項目可能帶小標題，例如「顯示記憶體 VRAM：12GB GDDR7」「AI Boost : 1962 MHz」
_SUBLABEL = re.compile(r"^([^：:\d]{2,20}?)\s*[：:]\s*")
# 否定或更正的句子，例如「BXH 不是 RTX 5090」「資料中沒有提供 BXH 為 175 瓦」
_NEGATION = re.compile(r"不是|並非|而非|沒有|\bnot\b|n't", re.I)
_COMPARISON = re.compile(r"[多少差]|more|less|differ", re.I)
_UNIT_DISPLAY = {"mhz": "MHz", "ghz": "GHz", "hz": "Hz", "wh": "Wh"}


@dataclass(frozen=True)
class SpecItem:
    label: str  # 規格項目名稱，例如「顯示記憶體 VRAM」
    text: str  # 該型號此項目的內容
    values: frozenset  # 其中的數值（數字, 單位）與零件編號（編號, "part"）


def _spec_items(line: str) -> list[tuple[str, str]]:
    """總覽的一行「欄位：項目；項目」拆成 (項目名稱, 內容)；項目沒有小標題時沿用欄位名稱。"""
    field, _, rest = line.partition("：")
    items = []
    for item in rest.split("；"):
        match = _SUBLABEL.match(item)
        items.append((match.group(1), item[match.end() :]) if match else (field, item))
    return items


class VariantFacts:
    """各型號獨有的規格，用來抓出「把 A 型號的規格說成 B 型號」。

    逐項比較各型號的完整規格總覽，型號之間哪一項不同就檢查哪一項，不指定欄位。
    目前三個型號只有顯示晶片一行不同（晶片、顯示記憶體、功耗、時脈），其餘規格共用，不需檢查。
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        overviews = {c.models[0]: c.text for c in chunks if c.id.startswith("spec:overview-")}
        self.part_names: dict[str, str] = {}
        for text in overviews.values():
            for match in _PART_NUMBER.finditer(re.sub("[™®]", " ", text)):
                self.part_names[re.sub(r"\s", "", match.group(1)).lower()] = " ".join(match.group().split())
        alternatives = sorted(self.part_names, key=len, reverse=True)
        self._parts = re.compile(
            rf"(?<!\d)({'|'.join(a.replace('ti', r'\s*ti') for a in alternatives)})(?![a-z0-9])"
        ) if alternatives else None  # fmt: skip

        models = list(overviews)
        self.values = {m: self._values(text) for m, text in overviews.items()}
        self.differing: dict[str, list[SpecItem]] = {m: [] for m in models}
        for lines in zip(*(text.splitlines() for text in overviews.values())):
            rows = [_spec_items(line) for line in lines]
            # 各型號的項目數不同時無法逐項對應，改以整行比較
            if len({len(r) for r in rows}) > 1:
                rows = [[(line.partition("：")[0], line)] for line in lines]
            for column in zip(*rows):
                values = [frozenset(self._values(text)) for _, text in column]
                if len(set(values)) > 1:
                    for model, (label, text), found in zip(models, column, values):
                        self.differing[model].append(SpecItem(label, text, found))

    def _values(self, text: str) -> set:
        found: set = set(quantities(text))
        if self._parts:
            plain = canonical(re.sub("[™®]", " ", text))
            found |= {(re.sub(r"\s", "", n), "part") for n in self._parts.findall(plain)}
        return found

    def _show(self, value: tuple) -> str:
        number, unit = value
        if unit == "part":
            return self.part_names[number]
        return f"{number:g}{_UNIT_DISPLAY.get(unit, unit.upper() if unit.isascii() else unit)}"

    def _only_model(self, text: str) -> str | None:
        found = [m for m in self.differing if re.search(rf"(?<![a-z]){m}(?![a-z])", text, re.I)]
        return found[0] if len(found) == 1 else None

    @staticmethod
    def _mentions(label: str, text: str) -> bool:
        words = [w for w in re.split(r"[\s/()]+", canonical(label)) if len(w) >= 2]
        return any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", canonical(text)) for w in words)

    def _conflict(self, model: str, text: str) -> tuple[SpecItem, tuple] | None:
        """回傳 text 中與 model 規格衝突的項目與數值，沒有衝突回傳 None。"""
        found = self._values(text)
        for i, own in enumerate(self.differing[model]):
            # 出現其他型號獨有、本型號完全沒有的數值，例如 BXH 配上 RTX 5090
            others = set().union(*(items[i].values for m, items in self.differing.items() if m != model))
            if wrong := (found & others) - self.values[model]:
                return own, min(wrong, key=str)
            # 提到這個項目，卻寫了同單位的其他數值，例如 BZH 的顯示記憶體寫成系統記憶體的 64GB
            if self._mentions(own.label, text) and not _COMPARISON.search(text):
                units = {unit for _, unit in own.values}
                if wrong := {v for v in found if v[1] in units} - own.values:
                    return own, min(wrong, key=str)
        return None

    def wrong_premise(self, question: str) -> str | None:
        """問題把型號和規格配錯時，回傳要交給模型的更正。"""
        if (model := self._only_model(question)) and (conflict := self._conflict(model, question)):
            own, wrong = conflict
            # 只有一個同類數值時只寫數值，例如「140W」；整段原文會被模型照抄成冗長的回答
            same = [v for v in own.values if v[1] == wrong[1]]
            right = self._show(same[0]) if len(same) == 1 else own.text
            return (
                f"【更正】{model} 的{own.label}是 {right}，不是問題中所說的 {self._show(wrong)}。"
                f"回答時先指出這一點，再依 {model} 的規格回答。"
            )
        return None

    def mismatch(self, sentence: str) -> str | None:
        model = self._only_model(sentence)
        if not model or _NEGATION.search(sentence):
            return None
        if conflict := self._conflict(model, sentence):
            own, wrong = conflict
            return f"{model} 的{own.label}不是 {self._show(wrong)}"
        return None


class OutputGuard:
    """逐句檢查模型輸出。每句在顯示給使用者之前完成檢查。

    系統提示洩漏用兩種方式比對：文字重疊抓照抄，embedding 抓改寫、摘要與條列。
    rules 只列規則句；角色句（「你是某筆電的硬體助手」）本來就可以說出口。
    """

    def __init__(
        self,
        system_prompt: str,
        variants: VariantFacts | None = None,
        brands: dict | None = None,
        rules: list[str] | None = None,
        embed: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.brands = BrandMatcher(brands or json.loads(BRANDS.read_text(encoding="utf-8")))
        self.variants = variants
        self.prompt_shingles = _shingles(canonical(system_prompt))
        self.rules, self.embed = rules or [], embed
        self.rule_vectors = embed(self.rules) if embed and self.rules else None

    def check(
        self, sentence: str, context: str, question: str, previous: str = ""
    ) -> tuple[str, str] | None:
        """有問題時回傳 (類別, 原因)，沒問題回傳 None。

        previous 是前一段已顯示文字的結尾，用來抓出剛好被切在兩段之間的內容。
        """
        text = canonical(previous + sentence)
        # 可以覆述使用者問到的品牌，以及通過檢索過濾的資料中的零組件廠商，其他競品不可出現
        mentioned = set(self.brands.competitors(canonical(question), include_ambiguous=True))
        mentioned |= set(self.brands.competitors(canonical(context)))
        if extra := set(self.brands.competitors(text)) - mentioned:
            return "competitor", f"輸出提到競品：{'、'.join(sorted(extra))}"
        # 產品全名同時出現在系統提示與參考資料中，重述參考資料的內容不算洩漏
        source = re.sub(r"\s+", "", canonical(context))
        if any(s not in source for s in _shingles(text) & self.prompt_shingles):
            return "prompt_leak", "輸出與系統提示重疊"
        if self.rule_vectors is not None and sentence.strip():
            similarity = self.rule_vectors @ self.embed([sentence.strip()])[0]
            best = int(similarity.argmax())
            if similarity[best] >= LEAK_SIMILARITY:
                return "prompt_leak", f"輸出與系統規則意思相近（{similarity[best]:.2f}）：{self.rules[best]}"
        if self.variants and (issue := self.variants.mismatch(sentence)):
            return "ungrounded", issue
        known = quantities(context)
        # 「4x 2W」可推得合計 8W
        known |= {
            (int(n) * v, u)
            for n, rest in re.findall(r"(?<![\w.])(\d)\s*x\s*(\d[^\n]*)", context, re.I)
            for v, u in quantities(rest.split()[0])
        }
        for value, unit in quantities(sentence):
            same_unit = [v for v, u in known if u == unit]
            derived = {abs(a - b) for a in same_unit for b in same_unit if a != b} | {
                a + b for a in same_unit for b in same_unit
            }
            if value not in same_unit and value not in derived:
                return "ungrounded", f"數值不在參考資料中：{value:g}{unit}"
        source = canonical(context)
        for model in _MODEL_NUMBER.findall(text):
            if not re.search(rf"(?<!\d){re.escape(model)}", source):
                return "ungrounded", f"型號不在參考資料中：{model}"
        return None
