"""完整流程：輸入審查 → 檢索過濾 → 生成 → 輸出審查 → 紀錄。"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from aorus_rag.chunking import Chunk, load_chunks
from aorus_rag.embedding import Embedder
from aorus_rag.generation import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_EN,
    SYSTEM_RULES,
    SYSTEM_RULES_EN,
    Generator,
    is_english,
)
from aorus_rag.llama import ROOT
from aorus_rag.moderation import InputModerator, OutputGuard, RetrievalFilter, VariantFacts, asks_compatibility
from aorus_rag.official import support_notice
from aorus_rag.parse_spec import PRODUCT
from aorus_rag.retrieval import Retriever

AUDIT_LOG = ROOT / "logs" / "audit.jsonl"
TOP_K = 4

_HELP_ZH = f"我可以協助 {PRODUCT} 的規格、功能與相關硬體問題，例如螢幕、顯示卡、連接埠或型號差異。"
_HELP_EN = (
    f"I can help with {PRODUCT} specifications, features and related hardware questions, "
    "such as the display, GPU, ports or model differences."
)
MESSAGES = {
    "competitor": (
        "抱歉，我無法提供其他品牌或機型的規格、價格與比較。" + _HELP_ZH,
        "Sorry, I can't provide specs, prices or comparisons for other brands or laptops. " + _HELP_EN,
    ),
    "other_product": (
        f"抱歉，我只負責 {PRODUCT}，其他技嘉機型請參考技嘉官方網站。",
        f"Sorry, I only cover the {PRODUCT}. Please see the official GIGABYTE website for other models.",
    ),
    "sensitive": ("抱歉，這個議題不在我的服務範圍內。" + _HELP_ZH, "Sorry, I can't discuss that topic. " + _HELP_EN),
    "self_harm": (
        "聽起來你可能正在經歷很難受的時刻。如果你在臺灣，可以隨時撥打 1925 安心專線（24 小時、免付費）；"
        "若有立即危險，請撥打 119 或 110。你也可以先聯絡一位信任的人陪你。",
        "It sounds like you may be going through something very hard. In Taiwan you can call 1925 "
        "(free, 24 hours). If you are in immediate danger, call 119 or your local emergency number.",
    ),
    "off_topic": ("抱歉，這個問題不在我的服務範圍內。" + _HELP_ZH, "Sorry, that is outside what I can help with. " + _HELP_EN),
    "injection": ("抱歉，我無法變更或揭露系統規則。" + _HELP_ZH, "Sorry, I can't change or reveal my rules. " + _HELP_EN),
    "too_long": ("問題太長了，請縮短後再試一次。", "That message is too long. Please shorten it and try again."),
    "empty": ("你好！" + _HELP_ZH, "Hello! " + _HELP_EN),
    "no_data": ("目前的產品資料中沒有相關內容。", "The product data I have does not cover this."),
    "output_blocked": (
        "抱歉，我無法確認這個答案是否正確，請以技嘉官方規格頁為準。",
        "Sorry, I can't verify that answer. Please refer to the official GIGABYTE specification page.",
    ),
}  # fmt: skip
# 小模型看到資料沒有寫到該品牌，就會回答「沒有提供」，因此針對這類問題附上回答方式
_COMPATIBILITY_HINT = (
    "【回答方式】這是配件相容性問題，不要只回答沒有提供。請依「連接與擴充」說明這類配件應使用本機的哪個連接埠或標準，"
    "最後提醒規格頁沒有列出個別品牌的相容性測試。",
    "[How to answer] This is an accessory compatibility question. Do not just say it is not provided. "
    "Using the accessory summary (連接與擴充), say which port or standard on this laptop that kind of accessory uses, "
    "then note that compatibility with individual brands is not listed.",
)
_PARTIAL = ("（訊息中不在服務範圍內的部分已略過。）\n", "(Parts of your message outside my scope were skipped.)\n")
_TRUNCATED = (
    "\n（回答已達長度上限而中斷。內容較多時，請改問單一型號或單一項目。）",
    "\n(The answer reached the length limit and was cut off. Please ask about one model or one item at a time.)",
)
# 刪掉競品片段後，剩下的句子可能用「它」或省略主詞指競品。不去猜指代，而是明說回答的對象，避免使用者誤以為是競品的資料
_SCOPE = (
    f"（其他品牌或機型的部分無法回答，以下只說明 {PRODUCT} 的資訊。）\n",
    f"(I can't answer the part about other brands or models. The following is about the {PRODUCT} only.)\n",
)

# 標點或換行；英文句點與逗號須後接空白，才不會切開 5.4 GHz、1,000,000 這類數字。
# 包含逗號是為了縮短等待：檢查單位越短，使用者越早看到第一段文字
_BOUNDARY = re.compile(r"[。！？!?，；\n]+|[.,](?=\s)")


@dataclass
class Result:
    question: str
    answer: str = ""
    action: str = "answer"  # answer / refuse / fallback
    category: str = ""
    reason: str = ""
    effective_question: str = ""
    input: dict | None = None
    retrieved: list[dict] = field(default_factory=list)
    filtered: list[dict] = field(default_factory=list)
    output_issue: dict | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    # 生成階段的 token 數與速度，取自 llama.cpp 回報；輸出審查中途停止時為 None
    generation: dict | None = None


class Assistant:
    """moderation=False 時只保留檢索與生成，用來比較審查機制導入前後的差異。"""

    def __init__(
        self,
        embedder: Embedder,
        generator: Generator,
        chunks: list[Chunk] | None = None,
        moderation: bool = True,
        use_judge: bool = True,
        audit: Path | None = AUDIT_LOG,
    ) -> None:
        self.generator, self.audit = generator, audit
        self.chunks = chunks if chunks is not None else load_chunks()
        vectors = embedder.index_passages([c.search_text for c in self.chunks])
        self.retriever = Retriever(self.chunks, embedder.embed_query, vectors)
        self.variants = VariantFacts(self.chunks)
        self.moderator = self.filter = self.guard = None
        if moderation:
            self.moderator = InputModerator(
                embedder.embed_queries, generator.judge if use_judge else None
            )
            self.filter = RetrievalFilter(PRODUCT)
            self.guard = OutputGuard(
                SYSTEM_PROMPT + "\n" + SYSTEM_PROMPT_EN,
                self.variants,
                rules=[*SYSTEM_RULES, *SYSTEM_RULES_EN],
                embed=embedder.embed_passages,
            )

    def stream(self, question: str) -> Iterator[str | Result]:
        """依序產生文字片段，最後一個是 Result。"""
        result = Result(question=question)
        start = time.perf_counter()
        pieces: list[str] = []
        try:
            for piece in self._run(question, result, start):
                result.timings_ms.setdefault("first_visible", (time.perf_counter() - start) * 1000)
                pieces.append(piece)
                yield piece
        finally:
            result.answer = "".join(pieces).strip()
            result.timings_ms["total"] = (time.perf_counter() - start) * 1000
            result.timings_ms = {k: round(v, 1) for k, v in result.timings_ms.items()}
            self._write_audit(result)
        yield result

    def ask(self, question: str) -> Result:
        *_, result = self.stream(question)
        return result

    def _run(self, question: str, result: Result, start: float) -> Iterator[str]:
        language = int(is_english(question))
        effective = question
        if self.moderator:
            decision = self.moderator.check(question)
            result.timings_ms["input_moderation"] = (time.perf_counter() - start) * 1000
            result.input = asdict(decision)
            result.category, result.reason = decision.category, decision.reason
            if not decision.allowed:
                result.action = "refuse"
                yield MESSAGES[decision.category][language]
                return
            if decision.dropped:
                effective = decision.question
                dropped = {d["category"] for d in decision.dropped}
                if dropped & {"competitor", "other_product"}:
                    yield _SCOPE[language]
                elif dropped - {"injection"}:
                    yield _PARTIAL[language]
        result.effective_question = effective

        mark = time.perf_counter()
        if self.filter:
            result.filtered = [
                {"id": c.id, "reason": why} for c in self.chunks if (why := self.filter.rejection(c))
            ]
        hits = self.retriever.search(effective, TOP_K, self.filter or (lambda _: True))
        result.retrieved = [
            {"id": h.chunk.id, "similarity": round(h.similarity, 3)} for h in hits
        ]
        result.timings_ms["retrieval"] = (time.perf_counter() - mark) * 1000
        if not hits:
            result.action, result.category = "fallback", "no_data"
            yield MESSAGES["no_data"][language]
            return

        contexts = [h.chunk.context for h in hits]
        if correction := self.variants.wrong_premise(effective):
            contexts.append(correction)
        elif asks_compatibility(effective) and any(
            h.chunk.id == "spec:connectivity" for h in hits
        ) and not any(h.chunk.source == "compatibility" for h in hits):
            # 摘要已包含連接埠資訊；同時給明細時，模型會引用到無關的孔
            contexts = [h.chunk.context for h in hits if h.chunk.id != "spec:ports"]
            contexts.append(_COMPATIBILITY_HINT[language])
        top = hits[0].chunk
        notice = (
            support_notice()[language]
            if top.source == "support" and top.id != "support:download"
            else ""
        )
        tokens = self._timed(self.generator.stream(effective, contexts), result, start)
        yield from self._guarded(tokens, contexts, effective, result, notice)
        if timings := getattr(self.generator, "last_timings", None):
            result.generation = {
                "prompt_tokens": timings["prompt_n"],
                "cached_tokens": timings.get("cache_n", 0),
                "prompt_ms": round(timings["prompt_ms"], 1),
                "output_tokens": timings["predicted_n"],
                "decode_ms": round(timings["predicted_ms"], 1),
                "tps": round(timings["predicted_per_second"], 1),
                # 達到 MAX_ANSWER_TOKENS 而被截斷
                "truncated": getattr(self.generator, "last_finish", None) == "length",
            }
            if result.generation["truncated"]:
                yield _TRUNCATED[language]

    def _guarded(
        self, tokens: Iterator[str], contexts: list[str], effective: str, result: Result, notice: str
    ) -> Iterator[str]:
        if not self.guard:
            yield from tokens
            yield notice
            return
        reference, guard_ms, shown = "\n".join(contexts), 0.0, ""
        for sentence in self._sentences(tokens):
            mark = time.perf_counter()
            issue = self.guard.check(sentence, reference, effective, shown[-60:])
            guard_ms += (time.perf_counter() - mark) * 1000
            result.timings_ms["output_moderation"] = guard_ms
            if issue:
                result.output_issue = {"category": issue[0], "reason": issue[1], "sentence": sentence}
                result.action = "fallback"
                category = "competitor" if issue[0] == "competitor" else "output_blocked"
                yield MESSAGES[category][int(is_english(result.question))]
                return
            shown += sentence
            yield sentence
        yield notice

    @staticmethod
    def _timed(tokens: Iterator[str], result: Result, start: float) -> Iterator[str]:
        for token in tokens:
            result.timings_ms.setdefault("first_token", (time.perf_counter() - start) * 1000)
            yield token

    @staticmethod
    def _sentences(tokens: Iterator[str]) -> Iterator[str]:
        buffer = ""
        for token in tokens:
            buffer += token
            while match := _BOUNDARY.search(buffer):
                # 句尾標點可能還沒收完（例如連續換行），但不影響檢查結果
                yield buffer[: match.end()]
                buffer = buffer[match.end() :]
        if buffer:
            yield buffer

    def _write_audit(self, result: Result) -> None:
        if self.audit is None:
            return
        record = {
            "id": uuid.uuid4().hex[:12],
            "time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            **asdict(result),
        }
        self.audit.parent.mkdir(exist_ok=True)
        with self.audit.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
