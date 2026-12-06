"""The identity check: a classics recipe whose builder shares nothing with the record's name."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from menagerie.pipeline import DataLayout, inputs, standin
from menagerie.pipeline.records import ModelRecord, Recipe


def _data(tmp_path: Path, **modules: str) -> DataLayout:
    classics = tmp_path / "classics"
    classics.mkdir()
    for name, text in modules.items():
        (classics / f"{name}.py").write_text(text, encoding="utf-8")
    (tmp_path / "data").mkdir()
    return DataLayout(tmp_path / "data")


def _model(name: str, module: str, fn: str = "build", family: str | None = None) -> ModelRecord:
    recipe = Recipe(rev="0123456789ab", kind="classic", env="torch-main", backend="torch",
                    input=inputs.contract("randn", (2, 8)), adapter=f"menagerie.classics.{module}:{fn}")
    return ModelRecord(id="m1", name=name, zoo="unregistered-classics-pytorch",
                       family=family or f"f-{name.lower()}", source_case="classic", variant="",
                       delta={}, recipe=recipe)


RWKV = '"""RWKV-7 Goose: generalized delta-rule WKV recurrence."""\n'
LONG = '"""Temporal sequence models.\n\n' + "x " * 300 + '\nVIBE and UniVLA live in this module."""\n'


def test_a_builder_of_another_model_is_a_blocking_mismatch(tmp_path: Path) -> None:
    data = _data(tmp_path, rwkv7_goose=RWKV)
    hit = standin.identity(_model("RENet", "rwkv7_goose", "build_rwkv_v7_goose"), data)
    assert hit is not None and hit[0] == standin.IDENTITY_BLOCKING
    assert "shares nothing" in hit[1]


def test_a_copied_citation_does_not_rescue_a_mismatch(tmp_path: Path) -> None:
    data = _data(tmp_path, rwkv7_goose=RWKV)
    hit = standin.identity(_model("RENet", "rwkv7_goose"), data, title="RWKV-7 Goose")
    assert hit is not None and hit[0] == standin.IDENTITY_BLOCKING
    assert "copied citation" in hit[1]


def test_the_name_in_the_module_the_function_or_the_call_passes(tmp_path: Path) -> None:
    data = _data(tmp_path, paddledet_mask_rcnn=RWKV, shared=RWKV)
    assert standin.identity(_model("maskrcnn_resnet50_fpn", "paddledet_mask_rcnn"), data) is None
    assert standin.identity(_model("RENet", "shared", "build_renet"), data) is None
    other = dataclasses.replace(_model("RENet", "shared"), recipe=dataclasses.replace(
        _model("RENet", "shared").recipe, args=("renet",)))
    assert standin.identity(other, data) is None


def test_a_name_found_only_late_in_the_docstring_is_report_only(tmp_path: Path) -> None:
    data = _data(tmp_path, temporal=LONG)
    hit = standin.identity(_model("vibe_pose", "temporal", family="f-vibe"), data)
    assert hit is not None and hit[0] == standin.IDENTITY_REPORT


def test_generic_words_and_other_recipe_kinds_do_not_count(tmp_path: Path) -> None:
    data = _data(tmp_path, compact=RWKV.replace("RWKV-7", "compact image text model"))
    hit = standin.identity(_model("gemma3:image-text-to-text", "compact", family="f-gemma3"), data)
    assert hit is not None and hit[0] == standin.IDENTITY_BLOCKING
    library = dataclasses.replace(_model("gemma3", "compact"), recipe=dataclasses.replace(
        _model("gemma3", "compact").recipe, kind="adapter", adapter="adapters/f-gemma3.py"))
    assert standin.identity(library, data) is None


def test_reviewed_list_keeps_judged_hits_and_ignores_comments(tmp_path: Path) -> None:
    data = _data(tmp_path)
    (data.root / "identity_reviewed.tsv").write_text(
        "# header\nm5\tfamily\tclose relative\nm6\tgrandfathered\tnot read\n", encoding="utf-8")
    assert standin.reviewed(data) == {"m5": ("family", "close relative"),
                                      "m6": ("grandfathered", "not read")}
    assert standin.reviewed(DataLayout(tmp_path / "none")) == {}
