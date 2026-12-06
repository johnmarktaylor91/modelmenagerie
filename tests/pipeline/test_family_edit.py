
import pytest

from menagerie.pipeline import DataLayout, family_edit, read_json, write_json
from menagerie.pipeline.records import Availability, Identity, Member, ModelRecord, Packet, RecordError, Search, Source


def family(data, key, ids):
    packet = Packet(family=key, members=tuple(Member(i) for i in ids),
                    identity=Identity(key[2:]), by="research", written="2026-01-01T00:00:00Z",
                    sources=(Source(sid="s1", role="code", url=f"https://example.com/{key}"),),
                    code_order=("s1",), availability=Availability("not_found", "found", "not_found", "insufficient"),
                    search=Search(places=("repository",)))
    write_json(packet, data.packet(key))
    for i in ids:
        write_json(ModelRecord(id=i, family=key, name=i, zoo="example", source_case="vendor"),
                   data.model(i))
    return packet


def test_split_partitions_members_and_preserves_source_family_on_refusal(tmp_path):
    data = DataLayout(tmp_path)
    original = family(data, "f-mixed", ["m10", "m11"])
    with pytest.raises(RecordError):
        family_edit.split("f-mixed", {"f-one": ["m10"], "f-two": ["m10"]}, data=data)
    assert read_json(Packet, data.packet("f-mixed")) == original
    family_edit.split("f-mixed", {"f-mixed": ["m10"], "f-two": ["m11"]}, data=data)
    assert read_json(ModelRecord, data.model("m11")).family == "f-two"
    assert read_json(Packet, data.packet("f-two")).by == "family-split"
    assert read_json(Packet, data.packet("f-mixed")).sources == original.sources


def test_merge_resolves_source_collisions_and_rewrites_counts(tmp_path):
    data = DataLayout(tmp_path)
    family(data, "f-original", ["m10"])
    family(data, "f-variant", ["m11"])
    counts = data.cite("2026-12")
    counts.parent.mkdir()
    counts.write_text('{"family":"f-variant","openalex":22}\n')
    family_edit.merge("f-variant", "f-original", data=data)
    packet = read_json(Packet, data.packet("f-original"))
    assert packet.code_order == ("s1", "merged-s1")
    assert not data.packet("f-variant").exists()
    assert read_json(ModelRecord, data.model("m11")).family == "f-original"
    assert counts.read_text() == '{"family":"f-original","openalex":22}\n'
