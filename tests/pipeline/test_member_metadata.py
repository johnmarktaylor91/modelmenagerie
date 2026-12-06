from dataclasses import replace
from pathlib import Path

import pytest

from menagerie.pipeline import DataLayout, member_metadata, publish, read_json
from menagerie.pipeline.records import ModelRecord, Packet, RecordError

DATA = DataLayout(Path(__file__).resolve().parents[2] / "menagerie/data")


def test_plus_papers_and_base_models() -> None:
    rules = member_metadata.papers(DATA.root / "member-papers.jsonl")
    for stable_id, arxiv in (("m9277", "1802.02611"), ("m9961", "1807.10165"),
                             ("m2818", "1812.11703")):
        model = read_json(ModelRecord, DATA.model(stable_id))
        paper = member_metadata.match(model, rules)
        assert paper.citation.arxiv == arxiv
        record = {"stable_id": stable_id, **publish._member_paper_fields(model, paper)}
        assert member_metadata.annotate([record], {stable_id: model}, rules)["pages_checked"] == 1
        record["paper_url"] = "https://arxiv.org/abs/1706.05587"
        with pytest.raises(RecordError, match="wrong paper"):
            member_metadata.annotate([record], {stable_id: model}, rules)
    base = read_json(ModelRecord, DATA.model("m9353"))
    assert member_metadata.match(base, rules) is None


def test_encoder_notes_and_library_license_follow_recipe() -> None:
    model = read_json(ModelRecord, DATA.model("m9277"))
    packet = read_json(Packet, DATA.packet(model.family))
    assert publish._license(model, packet) == "MIT"
    other_only = replace(packet, sources=tuple(s for s in packet.sources if s.spdx != "MIT"))
    assert publish._license(model, other_only) == "unknown"
    row = {"stable_id": model.id, "summary_markdown": "A family description.",
           "summary_shared_with": 1}
    member_metadata.annotate([row], {model.id: model}, {})
    assert "resnet50 encoder" in row["member_note"]


def test_roster_identity_does_not_depend_on_curated_name_match() -> None:
    model = read_json(ModelRecord, DATA.model("m9277"))
    with pytest.raises(RecordError, match="requires paper"):
        member_metadata.check_roster_paper({"paper_url": "https://arxiv.org/abs/1706.05587"},
                                          model, "DeepLabV3+")
    with pytest.raises(RecordError, match="prose"):
        member_metadata.check_roster_paper({"paper_title": "Title\n\nSource: https://example.org"},
                                          model, "")


def test_scoped_family_prose_and_counted_parameter_fact() -> None:
    model = read_json(ModelRecord, DATA.model("m9277"))
    rules = member_metadata.papers(DATA.root / "member-papers.jsonl")
    paper = member_metadata.match(model, rules)
    row = {"stable_id": model.id, **publish._member_paper_fields(model, paper),
           "summary_markdown": "This model has 2 million parameters.", "summary_shared_with": 1,
           "param_count": 3_000_000, "params_source": "counted"}
    with pytest.raises(RecordError, match="summary lacks"):
        member_metadata.annotate([row], {model.id: model}, rules)
    row["summary_markdown"] = "**Background on DeepLabV3.**\n\n" + row["summary_markdown"]
    assert member_metadata.annotate([row], {model.id: model}, rules)["shared_parameter_claim_for_review"] == 1


def test_roster_calendar_year_requires_a_real_date() -> None:
    from menagerie.pipeline.records import RosterRow

    row = RosterRow(name="a", zoo="test", era="2021-05-10")
    assert publish._era_fields(None, row)["year"] == 2021
    assert publish._era_fields(None, replace(row, era="2021-02-30"))["year"] is None


def test_reviewed_classic_license_requires_the_exact_source() -> None:
    model = read_json(ModelRecord, DATA.model("m11804"))
    packet = read_json(Packet, DATA.packet(model.family))
    source = next(s for s in packet.sources if s.role == "code")
    assert member_metadata.classic_license(model, source)
    assert member_metadata.classic_license(model, replace(source, url="unrelated.py")) is None


def test_checked_summary_requires_recorded_basis_in_audit() -> None:
    model = read_json(ModelRecord, DATA.model("m9277"))
    row = {"stable_id": model.id, "summary_checked": True, "summary_markdown": "Grounded text."}
    assert member_metadata.annotate([row], {model.id: model}, {})["checked_summary_without_basis"] == 1
