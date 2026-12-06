"""Member-level publication identities and facts from each model's saved build."""
from __future__ import annotations

import csv
import functools
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from menagerie.pipeline import paper_check
from menagerie.pipeline.records import Citation, ModelRecord, Packet, RecordError, RosterRow, Source, from_dict


@dataclass(frozen=True)
class MemberPaper:
    name: re.Pattern[str]
    architecture: str
    citation: Citation
    count: int
    as_of: str
    member_fact: str | None
    summary_subject: str | None

    @property
    def url(self) -> str:
        if self.citation.arxiv:
            return f"https://arxiv.org/abs/{self.citation.arxiv}"
        return f"https://doi.org/{self.citation.doi}"


def papers(path: Path) -> dict[str, list[MemberPaper]]:
    result: dict[str, list[MemberPaper]] = defaultdict(list)
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            citation = from_dict(Citation, row["citation"])
            if not (citation.arxiv or citation.doi) or not citation.first_public:
                raise RecordError(f"Missing dated paper identifier for {row['architecture']}")
            result[row["family"]].append(MemberPaper(
                re.compile(row["name_pattern"], re.I), row["architecture"], citation,
                row["count"], row["as_of"], row.get("member_fact"), row.get("summary_subject")))
    return result


def match(model: ModelRecord, rules: Mapping[str, Sequence[MemberPaper]]) -> MemberPaper | None:
    hits = [r for r in rules.get(model.family, ()) if r.name.fullmatch(model.name)]
    if len(hits) > 1:
        raise RecordError(f"Conflicting paper identities for {model.id}")
    return next(iter(hits), None)


def library_key(source: Source) -> tuple[str, str] | None:
    if source.role == "library" and source.dist and source.version:
        return re.sub(r"[-_.]+", "-", source.dist.lower()), source.version
    return None


def library_licenses(packets: Mapping[str, Packet]) -> dict[tuple[str, str], str]:
    """SPDX evidence can transfer between symbols in exactly the same package release."""
    evidence: dict[tuple[str, str], set[str]] = defaultdict(set)
    for packet in packets.values():
        sources = {s.sid: s for s in packet.sources}
        for s in packet.sources:
            target = sources.get(s.of or "")
            if s.role == "license" and s.spdx and target and (key := library_key(target)):
                evidence[key].add(s.spdx)
    return {k: next(iter(values)) for k, values in evidence.items() if len(values) == 1}


@functools.cache
def classics_licenses() -> dict[str, str]:
    """Use the repository's reviewed, file-specific redistribution decisions and NOTICE."""
    root = Path(__file__).resolve().parents[2] / "public-export"
    if not (root / "classics-licences.tsv").is_file():
        return {}
    with (root / "classics-upstreams.tsv").open() as file:
        upstream = {r["upstream"]: r["spdx"] for r in csv.DictReader(file, delimiter="\t")}
    licenses = {}
    with (root / "classics-licences.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if row["decision"] != "keep":
                continue
            if row["reason"] == "original reimplementation":
                licenses[row["path"]] = "Apache-2.0"
            elif row["upstreams"]:
                terms = {upstream.get(repo) for repo in row["upstreams"].split(",")}
                if terms and None not in terms:
                    licenses[row["path"]] = " AND ".join(sorted(terms))
    return licenses


def classic_license(model: ModelRecord, source: Source) -> str | None:
    if source.role != "code" or not model.recipe or not model.recipe.adapter:
        return None
    module = model.recipe.adapter.partition(":")[0]
    path = module.replace(".", "/") + ".py"
    return classics_licenses().get(path) if source.url == path else None


def encoder(model: ModelRecord) -> str | None:
    if not model.recipe:
        return None
    value = model.recipe.kwargs.get("encoder_name") or model.recipe.config.get("encoder_name")
    return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._-]+", value) else None


def annotate(records: Sequence[dict[str, Any]], models: Mapping[str, ModelRecord],
             rules: Mapping[str, Sequence[MemberPaper]],
             roster: Mapping[str, RosterRow] | None = None) -> dict[str, int]:
    counts: Counter[str] = Counter()
    groups: dict[str, set[int]] = defaultdict(set)
    families = Counter(models[row["stable_id"]].family for row in records)
    for row in records:
        if row.get("summary_shared_with") and isinstance(row.get("param_count"), int):
            groups[row["summary_markdown"]].add(row["param_count"])
    for row in records:
        model = models[row["stable_id"]]
        raw = (roster or {}).get(model.id)
        verified = check_roster_paper(row, model, (raw.family or "") if raw else "")
        if verified:
            counts["roster_papers_verified"] += 1
        expected = match(model, rules)
        if expected:
            c = expected.citation
            if (row["paper_url"] != expected.url or row["paper_title"] != c.title
                    or row["year"] != int(c.first_public[:4]) or c.title not in row["bibtex"]):
                raise RecordError(f"{model.id} cites the wrong paper for {model.name}")
            counts["member_papers_verified"] += 1
        elif not verified and families[model.family] > 1 and row.get("paper_title"):
            title = row["paper_title"]
            if not paper_check.matches(paper_check.tokens([model.name]), title, title):
                counts["shared_family_paper_without_member_name_in_title"] += 1
        if expected and expected.summary_subject and row.get("summary_markdown"):
            if not row["summary_markdown"].startswith(f"**Background on {expected.summary_subject}.**"):
                raise RecordError(f"{model.id}: inherited summary lacks its paper subject")
        if row.get("summary_checked") and row.get("summary_markdown") and row.get("summary_basis") in (None, "none"):
            counts["checked_summary_without_basis"] += 1
        if not row.get("summary_shared_with"):
            continue
        if parameter_disagreement(row):
            counts["shared_parameter_claim_for_review"] += 1
        note = row.get("member_note") or ""
        backbone = encoder(model)
        if backbone and backbone.lower() not in note.lower():
            note = f"{note} This configuration uses the {backbone} encoder.".strip()
        elif (not note and len(groups[row["summary_markdown"]]) > 1 and row.get("param_count")
              and row.get("params_source") == "counted"):
            note = f"This configuration has {row['param_count']:,} parameters."
        row["member_note"] = note or None
        if not note:
            counts["shared_without_member_note"] += 1
    counts["pages_checked"] = len(records)
    return dict(counts)


# The roster preserves these significant suffixes; the historical packet id drops them.
# Check the roster independently of the model-name match used to assemble the page.
ROSTER_PAPERS = {
    ("f-deeplabv3", "deeplabv3"): "1706.05587",
    ("f-deeplabv3", "deeplabv3+"): "1802.02611",
    ("f-unet", "unet"): "1505.04597",
    ("f-unet", "unet++"): "1807.10165",
    ("f-siamrpn", "siamrpn"): "10.1109/cvpr.2018.00935",
    ("f-siamrpn", "siamrpn++"): "1812.11703",
    ("f-mimo-unet", "mimo-unet"): "2108.05054",
    ("f-mimo-unet", "mimo-unet+"): "2108.05054",
}


def check_roster_paper(row: Mapping[str, Any], model: ModelRecord, raw_family: str) -> bool:
    expected = ROSTER_PAPERS.get((model.family, raw_family.casefold()))
    if expected and (row.get("paper_url") or "").lower() not in {
            f"https://arxiv.org/abs/{expected}", f"https://doi.org/{expected}"}:
        raise RecordError(f"{model.id}: roster family {raw_family} requires paper {expected}")
    title = row.get("paper_title") or ""
    if "\n\n" in title or re.search(r"(?m)^\s*(?:Paper|Source): https?://", title):
        raise RecordError(f"{model.id}: prose from a source was used as a paper title")
    return expected is not None


_PARAMETER_CLAIM = re.compile(
    r"\b(?:this (?:model|network|configuration)|it) (?:has|contains|uses) "
    r"(?:about |approximately )?(\d[\d,]*(?:\.\d+)?)\s*(million|billion|[mb])? parameters\b", re.I)


def parameter_disagreement(row: Mapping[str, Any]) -> bool:
    """Report unqualified numeric claims that differ even allowing for rounded paper figures."""
    total = row.get("param_count")
    if not total or row.get("params_source") != "counted":
        return False
    for value, unit in _PARAMETER_CLAIM.findall(row.get("summary_markdown") or ""):
        scale = {"m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}.get(unit.lower(), 1)
        estimate = float(value.rstrip(".,").replace(",", "")) * scale
        if abs(estimate - total) > max(1, 0.05 * estimate):
            return True
    return False
