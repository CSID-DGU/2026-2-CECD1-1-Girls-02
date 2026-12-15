import hashlib

import pytest

from app.ai.evidence_gate import CoverageStatus, EvidenceSpan, GateDecision

SOURCE = "카테고리: 예시 질문: 가능한가요? 답변: 최소 주문금액 10,000원 이상부터 가능합니다."


def _span(text: str, **kw) -> EvidenceSpan:
    start = SOURCE.index(text)
    return EvidenceSpan("c1", "doc:1", text, start, start + len(text), **kw)


def test_status_vocabularies_are_fixed() -> None:
    assert [s.value for s in CoverageStatus] == ["SUPPORTED", "MISSING", "UNKNOWN", "CONFLICT"]
    assert [d.value for d in GateDecision] == ["SUFFICIENT", "UNCERTAIN", "INSUFFICIENT"]
    assert CoverageStatus("CONFLICT") is CoverageStatus.CONFLICT


def test_grounded_span() -> None:
    span = _span("10,000원 이상부터 가능")
    assert span.check(SOURCE) == []
    assert span.is_grounded_in(SOURCE)


def test_span_with_matching_source_hash() -> None:
    digest = hashlib.sha256(SOURCE.encode("utf-8")).hexdigest()
    assert _span("가능합니다", source_sha256=digest).check(SOURCE) == []
    assert _span("가능합니다", source_sha256="0" * 64).check(SOURCE) == ["source_sha256_mismatch"]


def test_span_shifted_offsets_are_detected() -> None:
    good = _span("최소 주문금액")
    shifted = EvidenceSpan("c1", "doc:1", good.text, good.start_offset + 1, good.end_offset + 1)
    assert shifted.check(SOURCE) == ["text_not_at_offsets"]


def test_span_not_in_source_is_detected() -> None:
    span = EvidenceSpan("c1", "doc:1", "20,000원", 0, 7)
    assert span.check(SOURCE) == ["text_not_in_source"]
    far = EvidenceSpan("c1", "doc:1", "x", 999, 1000)
    assert far.check(SOURCE) == ["offset_out_of_range"]


def test_span_offsets_must_match_text_length() -> None:
    with pytest.raises(ValueError):
        EvidenceSpan("c1", "doc:1", "abc", 0, 2)
    with pytest.raises(ValueError):
        EvidenceSpan("c1", "doc:1", "", 3, 2)
