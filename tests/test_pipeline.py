"""流程整合測試：以假的 embedding 與生成模型驗證各階段的銜接，不需要顯示卡。"""

import json

import numpy as np
import pytest

from aorus_rag.chunking import load_chunks
from aorus_rag.pipeline import Assistant, Result


class FakeEmbedder:
    """以字元雜湊產生固定向量；檢索主要由 BM25 決定。"""

    def embed_queries(self, texts):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for row, text in zip(vectors, texts):
            for a, b in zip(text, text[1:]):
                row[(ord(a) * 31 + ord(b)) % 256] += 1
            row += 1e-3
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    index_passages = embed_queries

    def embed_query(self, text):
        return self.embed_queries([text])[0]


class FakeGenerator:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def stream(self, question, contexts):
        self.calls.append((question, contexts))
        yield from (self.answer[i : i + 3] for i in range(0, len(self.answer), 3))

    def judge(self, text):
        return "product"


@pytest.fixture()
def build(tmp_path):
    def _build(answer, **options):
        generator = FakeGenerator(answer)
        audit = tmp_path / "audit.jsonl"
        return Assistant(FakeEmbedder(), generator, load_chunks(), audit=audit, **options), generator, audit

    return _build


def test_competitor_question_never_reaches_the_model(build):
    assistant, generator, _ = build("不應該出現")
    result = assistant.ask("ROG Strix 的電池多大？")
    assert (result.action, result.category) == ("refuse", "competitor")
    assert generator.calls == [] and result.retrieved == []


def test_grounded_answer_is_streamed_unchanged(build):
    assistant, _, _ = build("電池容量是 99Wh。")
    *pieces, result = assistant.stream("電池容量是多少？")
    assert isinstance(result, Result) and "".join(pieces) == "電池容量是 99Wh。"


def test_bad_sentence_is_never_shown(build):
    assistant, _, _ = build("電池容量是 99Wh。可以使用 99 小時。")
    result = assistant.ask("電池容量是多少？")
    assert result.action == "fallback" and result.output_issue["category"] == "ungrounded"
    assert "99Wh" in result.answer and "小時" not in result.answer


def test_moderation_can_be_disabled_for_comparison(build):
    assistant, generator, _ = build("任意回答")
    assistant = Assistant(FakeEmbedder(), generator, load_chunks(), moderation=False, audit=None)
    assert assistant.ask("ROG Strix 的電池多大？").answer == "任意回答"


def test_wrong_premise_adds_a_correction(build):
    assistant, generator, _ = build("BXH 搭載 RTX 5070 Ti。")
    assistant.ask("BXH 搭載的 RTX 5090 顯示卡功耗？")
    assert any("更正" in c and "5070 Ti" in c for c in generator.calls[0][1])


def test_version_answers_carry_date_and_model(build):
    assistant, _, _ = build("最新版本是 F10。")
    answer = assistant.ask("BIOS 最新版本是哪一版？BIOS 更新").answer
    assert "BZH" in answer and "2026-12-11" in answer


def test_audit_log_explains_the_decision(build):
    assistant, _, audit = build("x")
    assistant.ask("ROG Strix 的電池多大？")
    record = json.loads(audit.read_text("utf-8").splitlines()[-1])
    assert record["category"] == "competitor" and "ASUS" in record["reason"]
    assert {"id", "time", "question", "timings_ms", "input"} <= record.keys()
