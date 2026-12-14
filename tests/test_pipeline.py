"""流程整合測試：以假的 embedding 與生成模型驗證各階段的銜接，不需要顯示卡。"""

import json

import numpy as np
import pytest

from aorus_rag.chunking import load_chunks
from aorus_rag.moderation import InputDecision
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

    index_passages = embed_passages = embed_queries

    def embed_query(self, text):
        return self.embed_queries([text])[0]


class FakeGenerator:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def stream(self, question, contexts, **options):
        self.calls.append((question, contexts))
        self.options = options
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


def test_overview_question_retrieves_the_full_spec_of_that_model(build):
    """總覽沒有特例路徑：靠知識庫裡的總覽塊，經一般檢索取得。"""
    assistant, generator, _ = build("BYH 搭載 RTX 5080。")
    result = assistant.ask("介紹BYH")
    ids = [r["id"] for r in result.retrieved]
    material = "\n".join(generator.calls[0][1])
    assert "spec:overview-byh" in ids
    assert not {"spec:overview-bzh", "spec:overview-bxh", "spec:gpu-bzh", "spec:gpu-bxh"} & set(ids)
    for value in ("275HX", "RTX™ 5080", "OLED WQXGA", "99Wh", "HDMI 2.1", "WIFI 7", "2x SO-DIMM"):
        assert value in material


def test_dropped_competitor_part_is_announced_before_the_answer(build):
    """審查結果以固定值代替：假的 embedding 無法判斷殘句，這部分由 test_moderation 測試。"""
    assistant, generator, _ = build("電池容量是 99Wh。")
    assistant.moderator.check = lambda _: InputDecision(
        "allow", "product", "", "它的電池多大？", dropped=[{"text": "我在看 rog strix。", "category": "competitor"}]
    )
    answer = assistant.ask("我在看 ROG Strix。它的電池多大？").answer
    assert answer.startswith("（其他品牌或機型的部分無法回答") and "99Wh" in answer
    assert "rog" not in generator.calls[0][0].lower()


def test_model_comparison_does_not_read_as_missing_data():
    models = next(c for c in load_chunks() if c.id == "spec:models")
    assert "完全相同" in models.text and "數值見各規格欄位" in models.text


def test_generation_speed_is_recorded_from_server_timings(build):
    assistant, generator, _ = build("電池容量是 99Wh。")
    generator.last_timings = {"prompt_n": 120, "cache_n": 80, "prompt_ms": 30.0,
                              "predicted_n": 12, "predicted_ms": 100.0, "predicted_per_second": 120.0}  # fmt: skip
    result = assistant.ask("電池容量是多少？")
    assert result.generation == {"prompt_tokens": 120, "cached_tokens": 80, "prompt_ms": 30.0,
                                 "output_tokens": 12, "decode_ms": 100.0, "tps": 120.0, "truncated": False}  # fmt: skip


def test_refusal_has_no_generation_speed(build):
    assistant, generator, _ = build("不應該出現")
    generator.last_timings = {"prompt_n": 1, "predicted_n": 1, "prompt_ms": 1, "predicted_ms": 1, "predicted_per_second": 1}
    assert assistant.ask("ROG Strix 的電池多大？").generation is None


def test_truncated_answer_tells_the_user(build):
    assistant, generator, _ = build("電池容量是 99Wh。")
    generator.last_finish = "length"
    generator.last_timings = {"prompt_n": 1, "predicted_n": 1024, "prompt_ms": 1, "predicted_ms": 1, "predicted_per_second": 1}
    result = assistant.ask("電池容量是多少？")
    assert result.generation["truncated"] and result.answer.endswith("請改問單一型號或單一項目。）")
