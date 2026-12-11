"""自行實作的檢索：numpy 向量索引、BM25，以及兩者的排名融合（RRF）。"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from aorus_rag.chunking import Chunk

_REWRITES = [
    (re.compile(r"[®™©]"), " "),
    (re.compile(r"wi-?\s?fi"), "wifi"),
    (re.compile(r"\btb\s?(?=[345]\b)"), "thunderbolt "),
    (re.compile(r"dc[ip]{2}-?\s?3|dci-?\s?p3"), "dcip3"),  # 原網頁誤植為 DCIP-3
    (re.compile(r"type[\s-]?(?=[ac]\b)"), "type"),
]
# 幾乎每個問題都會出現、沒有鑑別力的詞。文件只有數十塊，IDF 不足以壓低它們的權重
_STOP = frozenset(
    "a an the is are was it its this that of to in on for and or do does did have has i my me "
    "what which how can could with 什麼 是什 麼是 這台 台的 多少 有多 可以 幾個 有幾".split()
)
_TOKEN = re.compile(r"[一-鿿]+|[a-z]+|\d+(?:\.\d+)?")


def normalize(text: str) -> str:
    # ™ 必須在 NFKC 之前移除，否則會變成字母 tm
    text = _REWRITES[0][0].sub(" ", text)
    text = unicodedata.normalize("NFKC", text).lower()
    for pattern, replacement in _REWRITES[1:]:
        text = pattern.sub(replacement, text)
    return text


def tokenize(text: str) -> list[str]:
    """英數以詞為單位、中文以相鄰兩字為單位；「5070Ti」會拆成 5070 與 ti。"""
    tokens = []
    for run in _TOKEN.findall(normalize(text)):
        if "一" <= run[0] <= "鿿":
            tokens += [run[i : i + 2] for i in range(len(run) - 1)] or [run]
        else:
            tokens.append(run)
    return [t for t in tokens if t not in _STOP]


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        counts = [Counter(tokenize(d)) for d in documents]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        n = len(documents)
        self.size = n
        self.weights: dict[str, np.ndarray] = {}
        for term in set().union(*counts):
            tf = np.array([c[term] for c in counts], dtype=np.float32)
            df = int((tf > 0).sum())
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            self.weights[term] = idf * tf * (k1 + 1) / (tf + norm)

    def scores(self, query: str) -> np.ndarray:
        total = np.zeros(self.size, dtype=np.float32)
        for term in set(tokenize(query)):
            if term in self.weights:
                total += self.weights[term]
        return total


class VectorIndex:
    """正規化向量的精確搜尋。資料只有數十塊，近似搜尋沒有好處。"""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = vectors

    def scores(self, query: np.ndarray) -> np.ndarray:
        return self.vectors @ query


def rrf(rankings: list[np.ndarray], size: int, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion：只用名次融合，不必校準 BM25 與餘弦相似度的尺度。"""
    fused = np.zeros(size, dtype=np.float64)
    for order in rankings:
        fused[order] += 1.0 / (k + 1 + np.arange(len(order)))
    return fused


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # 融合後的分數，只用於排序
    similarity: float  # 餘弦相似度；沒有使用向量檢索時為 nan


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embed_query: Callable[[str], np.ndarray] | None = None,
        vectors: np.ndarray | None = None,
        use_bm25: bool = True,
    ) -> None:
        if (embed_query is None) != (vectors is None):
            raise ValueError("embed_query 與 vectors 必須同時提供")
        if vectors is None and not use_bm25:
            raise ValueError("至少要啟用一種檢索方式")
        if vectors is not None and len(vectors) != len(chunks):
            raise ValueError("向量數量與 chunk 數量不符")
        self.chunks = chunks
        self.embed_query = embed_query
        self.index = VectorIndex(vectors) if vectors is not None else None
        self.bm25 = BM25([c.search_text for c in chunks]) if use_bm25 else None
        self.models = sorted({m for c in chunks for m in c.models})

    def mentioned_models(self, query: str) -> set[str]:
        return {m for m in self.models if re.search(rf"(?<![a-z]){m}(?![a-z])", query, re.I)}

    def search(
        self, query: str, top_k: int = 4, allowed: Callable[[Chunk], bool] = lambda _: True
    ) -> list[Hit]:
        """先排除不允許的資料再排序，被排除的內容不會占用名額，也不會進入後續流程。"""
        wanted = self.mentioned_models(query)
        candidates = np.array(
            [
                i
                for i, c in enumerate(self.chunks)
                if allowed(c) and (not wanted or not c.models or wanted & set(c.models))
            ],
            dtype=int,
        )
        if not len(candidates):
            return []
        rankings, similarity = [], np.full(len(self.chunks), np.nan)
        if self.index is not None:
            similarity = self.index.scores(self.embed_query(query))
            rankings.append(candidates[np.argsort(-similarity[candidates], kind="stable")])
        if self.bm25 is not None:
            scores = self.bm25.scores(query)
            matched = candidates[scores[candidates] > 0]
            rankings.append(matched[np.argsort(-scores[matched], kind="stable")])
        fused = rrf(rankings, len(self.chunks))
        order = candidates[np.argsort(-fused[candidates], kind="stable")][:top_k]
        return [Hit(self.chunks[i], float(fused[i]), float(similarity[i])) for i in order]
