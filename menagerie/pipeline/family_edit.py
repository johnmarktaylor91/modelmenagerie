"""Edit packet membership and its dependent records together in an offline Git worktree."""

from __future__ import annotations

import difflib
import json
import re
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from menagerie.pipeline import DataLayout, now, read_json
from menagerie.pipeline.records import (
    FAMILY_ID, Availability, Identity, ModelRecord, Packet, RecordError, Search, dumps,
)

Changes = dict[Path, tuple[str | None, str | None]]


def _key(key: str) -> str:
    if not isinstance(key, str) or not re.fullmatch(FAMILY_ID, key):
        raise RecordError(f"invalid family key: {key!r}")
    return key


def _change(changes: Changes, path: Path, value: str | None) -> None:
    prior = path.read_text() if path.exists() else None
    if value != prior:
        changes[path] = prior, value


def _apply(changes: Changes, data: DataLayout) -> list[str]:
    """Git checks all patch preimages before writing any of them."""
    patch = []
    for path, (old, new) in changes.items():
        name = path.relative_to(data.root).as_posix()
        patch.extend(difflib.unified_diff(
            (old or "").splitlines(True), (new or "").splitlines(True),
            "a/" + name if old is not None else "/dev/null",
            "b/" + name if new is not None else "/dev/null",
        ))
    if patch:
        subprocess.run(["git", "apply", "--whitespace=nowarn", "-p1",
                        "--directory=" + str(data.root.resolve()).lstrip("/")],
                       cwd="/", input="".join(patch), text=True, check=True)
    return [str(p.relative_to(data.root)) for p in changes]


def _records(packet: Packet, data: DataLayout) -> dict[str, ModelRecord]:
    records = {}
    for member in packet.members:
        path = data.model(member.id)
        if path.exists():
            model = read_json(ModelRecord, path)
            if model.family != packet.family:
                raise RecordError(f"{member.id} already belongs to {model.family}")
            records[member.id] = model
    return records


def _cite_rows(old: str, new: str | None, data: DataLayout, changes: Changes) -> None:
    for path in (data.root / "cite").glob("*.jsonl"):
        lines = path.read_text().splitlines(True)
        matched = [i for i, line in enumerate(lines) if old in line and json.loads(line)["family"] == old]
        if matched:
            for i in matched:
                row = json.loads(lines[i])
                row["family"] = new
                lines[i] = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" if new else ""
            _change(changes, path, "".join(lines))


def split(old: str, groups: dict[str, list[str]], *, data: DataLayout) -> dict:
    packet = read_json(Packet, data.packet(_key(old)))
    if not isinstance(groups, dict) or len(groups) < 2:
        raise RecordError("split requires at least two groups")
    for key, ids in groups.items():
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise RecordError(f"{key}: expected a nonempty list of member ids")
        if _key(key) != old and (data.packet(key).exists() or data.describe(key).exists()):
            raise RecordError(f"{key} already exists")
    if Counter(i for ids in groups.values() for i in ids) != Counter(m.id for m in packet.members):
        raise RecordError("groups must partition all current members exactly once")
    models = _records(packet, data)
    changes: Changes = {}
    for key, ids in groups.items():
        members = tuple(m for m in packet.members if m.id in ids)
        if key == old:
            result = replace(packet, members=members)
        else:
            needed = {s for i in ids if i in models and models[i].recipe for s in models[i].recipe.sources}
            sources = tuple(s for s in packet.sources if s.sid in needed or
                            any(t.of == s.sid and t.sid in needed for t in packet.sources))
            result = Packet(family=key, members=members, identity=Identity(canonical=key[2:]),
                            written=now(), by="family-split", sources=sources,
                            code_order=tuple(s.sid for s in sources if s.role in {"code", "library"}),
                            availability=Availability(paper="not_found", code="found" if sources else
                                                      "not_found", license="not_found", description="insufficient"),
                            search=Search(places=("previous member recipes",), note="2a research pending"))
        _change(changes, data.packet(key), dumps(result) + "\n")
        for i in ids:
            if i in models:
                _change(changes, data.model(i), dumps(replace(models[i], family=key)) + "\n")
    if old not in groups:
        _change(changes, data.packet(old), None)
        _cite_rows(old, None, data, changes)
    _change(changes, data.describe(old), None)
    return {"families": list(groups), "files": _apply(changes, data)}


def merge(old: str, new: str, *, data: DataLayout) -> dict:
    if _key(old) == _key(new):
        raise RecordError("choose two different families")
    donor = read_json(Packet, data.packet(old))
    target = read_json(Packet, data.packet(new))
    if {m.id for m in donor.members}.intersection(m.id for m in target.members):
        raise RecordError("overlapping member records")
    models = _records(donor, data)
    # Source ids are local to a packet. Every reference moves with its original evidence.
    occupied = {s.sid for s in target.sources}
    mapping = {}
    for s in donor.sources:
        sid = s.sid
        while sid in occupied:
            sid = "merged-" + sid
        occupied.add(sid)
        mapping[s.sid] = sid
    moved = tuple(replace(s, sid=mapping[s.sid], of=mapping.get(s.of, s.of)) for s in donor.sources)
    citation = target.citation
    if not citation and donor.citation:
        c = donor.citation
        citation = replace(c, from_=mapping.get(c.from_), bib=tuple(mapping[i] for i in c.bib))
    amendments = tuple(replace(a, evidence=tuple(mapping[i] for i in a.evidence)) for a in donor.amendments)
    merged = replace(target, members=target.members + donor.members, sources=target.sources + moved,
                     code_order=target.code_order + tuple(mapping[i] for i in donor.code_order),
                     claims=target.claims + tuple(replace(c, sid=mapping[c.sid]) for c in donor.claims),
                     amendments=amendments + target.amendments, citation=citation)
    changes: Changes = {}
    for i, model in models.items():
        recipe = model.recipe
        if recipe:
            recipe = replace(recipe, sources=tuple(mapping[s] for s in recipe.sources))
        _change(changes, data.model(i), dumps(replace(model, family=new, recipe=recipe)) + "\n")
    _change(changes, data.packet(new), dumps(merged) + "\n")
    _change(changes, data.packet(old), None)
    _change(changes, data.describe(old), None)
    _cite_rows(old, new, data, changes)
    return {"family": new, "files": _apply(changes, data)}
