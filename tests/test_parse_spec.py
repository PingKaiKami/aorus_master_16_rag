"""規格解析測試。預期值為人工對照產品頁填寫，不是從解析結果複製。"""

import json

import pytest

from aorus_rag.dom import parse_html
from aorus_rag.parse_spec import FIELDS, OUTPUT, SNAPSHOT, parse_cell, parse_spec

BZH, BYH, BXH = (f"AORUS MASTER 16 {s}" for s in ("BZH", "BYH", "BXH"))


@pytest.fixture(scope="module")
def html():
    return SNAPSHOT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def spec(html):
    return parse_spec(html)


def texts(spec, key, model=BZH):
    field = next(f for f in spec["fields"] if f["key"] == key)
    return [i["text"] for i in field["values"][model]["items"]]


def test_all_models_and_fields_present(spec):
    assert spec["models"] == [BZH, BYH, BXH]
    assert [f["key"] for f in spec["fields"]] == [key for key, _ in FIELDS.values()]
    assert all(list(f["values"]) == spec["models"] for f in spec["fields"])


@pytest.mark.parametrize(
    ("model", "gpu", "vram", "watt", "clock"),
    [
        (BZH, "RTX™ 5090 Laptop", "24GB GDDR7", "175W", "1797 MHz (1597 MHz"),
        (BYH, "RTX™ 5080 Laptop", "16GB GDDR7", "175W", "1902 MHz (1702 MHz"),
        (BXH, "RTX™ 5070 Ti Laptop", "12GB GDDR7", "140W", "1962 MHz (1762 MHz"),
    ],
)
def test_gpu_belongs_to_right_model(spec, model, gpu, vram, watt, clock):
    name, memory, power, boost = texts(spec, "gpu", model)
    assert gpu in name
    assert memory == vram
    assert power.startswith(watt)
    assert clock in boost


def test_only_gpu_differs(spec):
    assert [f["key"] for f in spec["fields"] if f["differs"]] == ["gpu"]


@pytest.mark.parametrize("model", [BZH, BYH, BXH])
@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("os", "Windows 11 Home"),
        ("cpu", "275HX"),
        ("display", "OLED WQXGA (2560×1600) 240Hz"),
        ("memory", "Up to 64GB DDR5 5600MHz"),
        ("storage", "1x PCIe Gen5 M.2 slot"),
        ("keyboard", "1.7mm Key-travel"),
        ("ports", "1 x HDMI 2.1"),
        ("audio", "4x 2W speakers"),
        ("communications", "WIFI 7 (802.11be 2x2)"),
        ("webcam", "FHD (1080p) IR Webcam"),
        ("security", "Firmware-based TPM"),
        ("battery", "Li-ion 99Wh"),
        ("adapter", "330W AC Adapter"),
        ("dimensions", "357 x 254 x 23~29.9 mm"),
        ("weight", "~2.5 kg"),
        ("color", "Dark Tide"),
    ],
)
def test_shared_specs(spec, model, key, expected):
    assert any(expected in t for t in texts(spec, key, model))


def test_ports_keep_side(spec):
    ports = next(f for f in spec["fields"] if f["key"] == "ports")["values"][BZH]["items"]
    side = {i["text"].split(" (")[0]: i["section"] for i in ports}
    assert len(ports) == 9
    assert side["1 x Type-C with Thunderbolt™5"] == "Left Side"
    assert side["1 x Type-C with Thunderbolt™4"] == "Right Side"


def test_notes_are_separated_from_specs():
    cell = parse_cell("Up to 64GB\n* 2x SO-DIMM\n\n**Second note\n175W Boost*")
    assert [i["text"] for i in cell["items"]] == ["Up to 64GB", "175W Boost*"]
    assert cell["notes"] == ["2x SO-DIMM", "Second note"]


def test_committed_json_is_up_to_date(spec):
    assert json.loads(OUTPUT.read_text(encoding="utf-8")) == spec


def test_snapshot_has_no_scripts_or_tracking(html):
    assert "<script" not in html
    assert {n.tag for n in parse_html(html).walk()} <= {
        "html", "head", "meta", "body", "div", "span", "h3", "br", "sup",
    }


# 結構改變時必須報錯，不能默默產生錯位的資料


def test_missing_model_column_fails(html):
    with pytest.raises(ValueError, match="個型號"):
        parse_spec(html.replace('<h3 class="product-title">AORUS MASTER 16 BXH</h3>', ""))


def test_unknown_field_fails(html):
    with pytest.raises(ValueError, match="未知的規格欄位"):
        parse_spec(html.replace("<div>電池</div>", "<div>新欄位</div>"))


def test_broken_row_numbers_fail(html):
    with pytest.raises(ValueError, match="不連續"):
        parse_spec(html.replace('data-spec-row="5"', 'data-spec-row="6"', 1))


def test_diff_flag_mismatch_fails(html):
    with pytest.raises(ValueError, match="差異判斷"):
        parse_spec(html.replace("Li-ion 99Wh", "Li-ion 80Wh", 1))
