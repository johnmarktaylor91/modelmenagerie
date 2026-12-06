"""Verify a paper against the publisher page saved by fetch page."""

from collections.abc import Sequence
from urllib.parse import urlsplit

from menagerie.pipeline import DataLayout, StoreLayout, store as blobs
from menagerie.pipeline.citecheck import norm_title
from menagerie.pipeline.records import Citation, Packet, RecordError, Source
from menagerie.pipeline.research import _Meta

HOSTS = frozenset({
    "proceedings.neurips.cc", "papers.nips.cc", "openaccess.thecvf.com",
    "proceedings.mlr.press", "aclanthology.org", "openreview.net", "ojs.aaai.org",
    "ijcai.org", "www.ijcai.org", "dl.acm.org", "ieeexplore.ieee.org", "link.springer.com",
})


def verified_url(packet: Packet) -> str | None:
    citation = packet.citation
    if not citation or citation.basis != "publisher page metadata" or citation.from_ not in citation.bib:
        return None
    for source in packet.sources:
        if source.sid == citation.from_ and source.blob and source.url and source.role in {"page", "paper"}:
            url = urlsplit(source.url)
            if url.scheme == "https" and url.netloc.lower() in HOSTS:
                return source.url
    return None


def agree(packet: Packet, ref: str, title: str, evidence: Sequence[str], *,
          store: StoreLayout, data: DataLayout) -> tuple[Citation, tuple[Source, ...], bool]:
    """Require the fetch index to bind the saved original HTML to the exact HTTPS URL."""
    url = urlsplit(ref)
    if url.scheme != "https" or url.netloc.lower() not in HOSTS:
        raise RecordError("unsupported proceedings publisher URL")
    page = next((s for s in packet.sources if s.sid in evidence and s.url == ref
                 and s.role in {"page", "paper"} and s.blob), None)
    if not page or not page.blob or not any(
        line.url == ref and not line.derived_from
        and line.mime.split(";")[0].strip() in {"text/html", "application/xhtml+xml"}
        for line in blobs._index_lines(page.blob, data)
    ):
        raise RecordError("proceedings decision requires the indexed publisher HTML as evidence")
    meta = _Meta()
    meta.feed(blobs.get(page.blob, store=store).read_text(encoding="utf-8", errors="replace"))
    titles = meta.tags.get("citation_title", [])
    if not norm_title(title) or not titles or any(norm_title(t) != norm_title(title) for t in titles):
        raise RecordError("proceedings page has no agreeing-title evidence")
    date = next(iter(meta.tags.get("citation_publication_date") or meta.tags.get("citation_date", [])), "")
    citation = Citation(title=titles[0], authors=tuple(meta.tags.get("citation_author", [])),
                        first_public=date.replace("/", "-") or None, basis="publisher page metadata",
                        from_=page.sid, bib=(page.sid,))
    return citation, (), False
