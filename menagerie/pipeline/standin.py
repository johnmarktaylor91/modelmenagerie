"""Stand-in detection: a substitute never publishes under the real model's name (decisions.md,
2026-10-03), whatever its label says.

A recipe is a stand-in, typed and refused, when

- its revision was typed ``standin:*`` for any model: a catalog row can share another row's
  recipe, revision and all, under its own id (m1778 ran m12019's typed dense recipe);
- it calls itself one: ``stand-in`` in the model's name or its delta.

A recipe whose adapter text is the adapter of a recipe typed ``standin:dense`` (under any file
name) but at another revision is flagged for a reader, not typed: one family adapter can build
the stand-in for one member and the library's own path for another (``f-schnet.py`` builds PyG's
SchNet on a hand-written radius graph and SchNetPack's SchNet on its own). Adapter source and
input notes are not searched for the word: import shims call themselves stand-ins too
(PlainMamba's mmcv glue), and a seeded input stands in for real data in every recipe.

``publish`` refuses every typed hit; ``sweep`` lists the hits not yet typed and the flags, and
with ``apply`` types the hits (a ledger row at the recipe's revision, and the record's give-up
when it holds none).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from menagerie.pipeline import DataLayout, now, read_json, write_json
from menagerie.pipeline.records import GiveUp, LedgerLine, LedgerRow, ModelRecord

SELF_DESCRIBED = re.compile(r"\bstand[- ]?ins?\b", re.IGNORECASE)
DENSE = "standin:dense"  # a self-described stand-in's class: a hand-written equivalent


@dataclass(frozen=True)
class Known:
    """What earlier typing marked: typed revisions and dense stand-in adapters' text digests."""

    revs: Mapping[str, tuple[str, str]]  # recipe revision -> (class, the model typed at it)
    adapters: Mapping[str, str]  # sha256 of a dense stand-in adapter's text -> its model


def _adapter_digest(model: ModelRecord, data: DataLayout, cache: dict[str, str | None]) -> str | None:
    """The sha256 of an adapter recipe's adapter file, read once per path; ``None`` without one."""

    recipe = model.recipe
    if recipe is None or recipe.kind != "adapter" or not recipe.adapter:
        return None
    if recipe.adapter not in cache:
        path = data.root / recipe.adapter
        cache[recipe.adapter] = (hashlib.sha256(path.read_bytes()).hexdigest()
                                 if path.is_file() else None)
    return cache[recipe.adapter]


def known(models: Iterable[ModelRecord], rows: Iterable[LedgerLine], *, data: DataLayout,
          cache: dict[str, str | None] | None = None) -> Known:
    """Every typed stand-in revision (ledger give-ups and records) and dense adapter digest."""

    cache = {} if cache is None else cache
    revs: dict[str, tuple[str, str]] = {}
    for row in rows:
        if isinstance(row, LedgerRow) and row.outcome == "giveup" and (
                row.cls or "").startswith("standin"):
            revs.setdefault(row.recipe_rev, (str(row.cls), row.id))
    models = [m for m in models if m.recipe is not None]
    for model in models:
        give = model.give_up
        if give is not None and give.cls.startswith("standin"):
            revs.setdefault(model.recipe.rev, (give.cls, model.id))  # type: ignore[union-attr]
    adapters: dict[str, str] = {}
    for model in models:
        typed = revs.get(model.recipe.rev)  # type: ignore[union-attr]
        if typed and typed[0] == DENSE and (digest := _adapter_digest(model, data, cache)):
            adapters.setdefault(digest, model.id)
    return Known(revs, adapters)


def _described(model: ModelRecord) -> str | None:
    texts = {"name": model.name, "delta": json.dumps(model.delta, sort_keys=True)}
    for where, text in texts.items():
        if found := SELF_DESCRIBED.search(text or ""):
            return f"its {where} calls it a {found[0].lower()}: {text[:160]!r}"
    return None


def detect(model: ModelRecord, found: Known) -> tuple[str, str] | None:
    """``(class, why)`` when the model's current recipe is a stand-in, else ``None``."""

    if model.recipe is None:
        return None
    rev = model.recipe.rev
    if rev in found.revs:
        cls, sid = found.revs[rev]
        return cls, f"recipe revision {rev} was typed {cls} for {sid}"
    why = _described(model)
    return (DENSE, why) if why else None


def flag(model: ModelRecord, found: Known, *, data: DataLayout,
         cache: dict[str, str | None] | None = None) -> str | None:
    """Why a reader should judge the recipe: it shares a dense stand-in's adapter text."""

    digest = _adapter_digest(model, data, {} if cache is None else cache)
    if digest is None or digest not in found.adapters or detect(model, found) is not None:
        return None
    return (f"its adapter {model.recipe.adapter} is the adapter of {found.adapters[digest]}'s "  # type: ignore[union-attr]
            "dense stand-in recipe; check which path this member builds")


# --- identity check: does the builder module implement the model the record names? -------------

IDENTITY_BLOCKING = "identity:mismatch"  # a clear mismatch: the page may not publish
IDENTITY_REPORT = "identity:family"  # name found only in the builder's wider text: judge by fidelity
_GENERIC = frozenset(
    "model models net nets network build builder compact classic classics transformer transformers "
    "text image vision language speech audio frontier vlm moe base large small tiny huge giant hf "
    "seq2seq the and for with from torch pytorch example input forward layer block module mini "
    "unified generalized recurrent attention encoder decoder diffusion graph neural deep learning "
    "conv convolutional mlp lstm gnn rnn gan vae unet resnet vit".split())
_HEAD = 400  # characters of a builder's docstrings that name what it builds


def _words(text: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _GENERIC}


def _builder_text(model: ModelRecord, data: DataLayout) -> tuple[str, str, str] | None:
    """``(identifiers, head, rest)`` of a classics recipe's builder: module and function names, the
    docstring heads, and the module docstring's remainder; ``None`` for any other recipe kind."""

    recipe = model.recipe
    if recipe is None or recipe.kind != "classic" or not recipe.adapter:
        return None
    module, _, fn = recipe.adapter.partition(":")
    path = data.root.parent / (module.removeprefix("menagerie.").replace(".", "/") + ".py")
    if not path.is_file():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mod_doc = ast.get_docstring(tree) or ""
    fn_doc = next((ast.get_docstring(n) or "" for n in tree.body
                   if isinstance(n, ast.FunctionDef) and n.name == fn), "")
    call = json.dumps([recipe.args, recipe.kwargs, recipe.config], default=str)  # a generic builder
    return f"{module.rsplit('.', 1)[-1]} {fn} {call}", f"{mod_doc[:_HEAD]} {fn_doc[:_HEAD]}", mod_doc[_HEAD:]


def _shares(words: set[str], text: str) -> bool:
    flat = re.sub(r"[^a-z0-9]+", "", text.lower())  # "maskrcnn" is in "paddledet_mask_rcnn"
    return any(len(w) >= 4 and w in flat or w in _words(text) for w in words)


def reviewed(data: DataLayout) -> dict[str, tuple[str, str]]:
    """``identity_reviewed.tsv``: record id -> (verdict, note) for a mismatch a reader judged.

    Verdicts: ``family`` (a close relative or a generic builder of the family: keeps its page),
    ``grandfathered`` (found when the check was added, not individually read). A hit not listed
    here is new, and ``publish`` refuses it."""

    path = data.root / "identity_reviewed.tsv"
    found: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        if line.strip() and not line.startswith("#"):
            sid, verdict, *note = line.split("\t")
            found[sid] = (verdict, " ".join(note))
    return found


def identity(model: ModelRecord, data: DataLayout, *, title: str = "") -> tuple[str, str] | None:
    """``(class, why)`` when a classics recipe's builder shares nothing with the record's name.

    Compares the record's name (the part before ``:``), family and the paper title when the packet
    has one with the builder's module and function names and the heads of their docstrings.
    ``identity:mismatch`` (blocking: share nothing, whatever the title says, since a citation
    copied from the builder matches it by construction) when none of the name, family and title
    words appears in the builder text; ``identity:family`` (report only) when the name words
    appear only past the docstring head, a family stand-in to judge by fidelity review. Adapter
    and library recipes are not checked: they build the library's class under the member's name.
    """

    text = _builder_text(model, data)
    if text is None:
        return None
    names = _words(model.name) | _words(model.family.removeprefix("f-"))
    if not names:
        return None
    idents, head, rest = text
    if _shares(names, f"{idents} {head}"):
        return None
    if _shares(names, rest):
        return IDENTITY_REPORT, (f"{model.name} appears only in the later text of "
                                 f"{model.recipe.adapter}'s module docstring")  # type: ignore[union-attr]
    why = f"{model.name!r} shares nothing with its builder {model.recipe.adapter}"  # type: ignore[union-attr]
    if title and _shares(_words(title), f"{idents} {head} {rest}"):
        why += f" (the paper title {title!r} matches the builder, not the name: a copied citation)"
    return IDENTITY_BLOCKING, why


def sweep(*, data: DataLayout, apply: bool = False) -> dict[str, list[dict[str, Any]]]:
    """``typed``: stand-ins not typed at their current revision yet (with ``apply``, each gets a
    give-up row at that revision and the record's give-up when it holds none); ``flagged``:
    recipes sharing a dense stand-in's adapter, for a reader; ``blocking`` and ``report``: the
    identity check's hits (``identity``), never typed by the sweep: ``publish`` refuses the
    blocking ones that ``identity_reviewed.tsv`` does not list."""

    from menagerie.pipeline import ledger, runner

    rows = ledger.read_all(data=data)
    models = [read_json(ModelRecord, p) for p in sorted(data.root.glob("models/*/*.json"))]
    cache: dict[str, str | None] = {}
    found = known(models, rows, data=data, cache=cache)
    done = {(r.id, r.recipe_rev) for r in rows if isinstance(r, LedgerRow)
            and r.outcome == "giveup" and (r.cls or "").startswith("standin")}
    typed, flagged, new_rows = [], [], []
    identity_hits: dict[str, list[dict[str, Any]]] = {"blocking": [], "report": []}
    seen = reviewed(data)
    for model in models:
        if (hit := identity(model, data)) is not None:
            kind = "blocking" if hit[0] == IDENTITY_BLOCKING and model.id not in seen else "report"
            identity_hits[kind].append({"id": model.id, "name": model.name, "why": hit[1]})
        if (why := flag(model, found, data=data, cache=cache)) is not None:
            flagged.append({"id": model.id, "rev": model.recipe.rev, "why": why})  # type: ignore[union-attr]
        hit = detect(model, found)
        own = model.give_up is not None and model.give_up.cls.startswith("standin")
        if hit is None or own or (model.id, model.recipe.rev) in done:  # type: ignore[union-attr]
            continue
        cls, why = hit
        recipe = model.recipe
        assert recipe is not None  # detect returns None without a recipe
        give = GiveUp(cls=cls, reason=f"stand-in: {why}", at=now(), by="script")
        typed.append({"id": model.id, "rev": recipe.rev, "class": cls, "why": why,
                      "record": model.give_up is None})
        if not apply:
            continue
        new_rows.append(LedgerRow(id=model.id, stage="forward", at=give.at,
                                  host=runner.host_label(), env=recipe.env, recipe_rev=recipe.rev,
                                  outcome="giveup", cls=cls, msg=give.reason[:300]))
        if model.give_up is None:
            write_json(replace(model, give_up=give), data.model(model.id))
    if new_rows:
        ledger.append(new_rows, data=data)
    return {"typed": typed, "flagged": flagged, **identity_hits}
