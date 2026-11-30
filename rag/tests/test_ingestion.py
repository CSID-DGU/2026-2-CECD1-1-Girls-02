import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ingestion import (
    OFFICIAL_COLLECTION,
    VOC_COLLECTION,
    IngestionError,
    _assert_indexable,
    chunk_text,
    make_chunks,
    parse_record,
)
from app.retrieval.contracts import KnowledgeScope, SearchFilter
from app.retrieval.filters import chroma_where


class IngestionTests(unittest.TestCase):
    def test_masks_direct_identifiers_before_chunking(self):
        record = parse_record({"source_id": "faq-001", "title": "Synthetic FAQ", "text": "문의는 test@example.com 또는 010-1234-5678로 주세요.", "document_version": "2026-01", "source_type": "official", "category": "GENERAL"}, "official")
        chunks, counts = make_chunks(record, OFFICIAL_COLLECTION)
        self.assertEqual(counts, {"email": 1, "phone": 1})
        self.assertNotIn("test@example.com", chunks[0].text)
        self.assertEqual(chunks[0].metadata["usage_scope"], "DRAFT_ONLY")

    def test_voc_is_never_policy_scope(self):
        # Fixture follows the current approval policy: only an explicitly approved,
        # agent-only HISTORICAL_CASE record may be indexed into the VOC collection.
        record = parse_record({"source_id": "case-001", "title": "Synthetic case", "text": "No personal data.", "document_version": "2026-01", "source_type": "voc", "case_status": "READY_FOR_REVIEW", "allowed_use": "AGENT_REFERENCE_ONLY", "review_status": "APPROVED", "raw_status": "ACTIVE", "authority_level": "HISTORICAL_CASE"}, "voc")
        chunks, _ = make_chunks(record, VOC_COLLECTION)
        metadata = chunks[0].metadata
        self.assertEqual(metadata["usage_scope"], "AGENT_REFERENCE_ONLY")
        self.assertEqual(metadata["knowledge_scope"], "voc")
        self.assertEqual(metadata["authority_level"], "HISTORICAL_CASE")
        _assert_indexable(chunks, VOC_COLLECTION)
        # The same chunk is never acceptable as official policy evidence.
        with self.assertRaises(IngestionError):
            _assert_indexable(chunks, OFFICIAL_COLLECTION)
        official_where = chroma_where(SearchFilter(scope=KnowledgeScope.OFFICIAL))
        self.assertIn({"knowledge_scope": "official"}, official_where["$and"])
        self.assertIn({"allowed_use": "DRAFT_ONLY"}, official_where["$and"])

    def test_unapproved_voc_cannot_be_indexed(self):
        record = parse_record({"source_id": "case-002", "title": "Synthetic case", "text": "No personal data.", "document_version": "2026-01", "source_type": "voc", "case_status": "READY_FOR_REVIEW", "allowed_use": "AGENT_REFERENCE_ONLY", "review_status": "PENDING_REVIEW", "raw_status": "ACTIVE"}, "voc")
        chunks, _ = make_chunks(record, VOC_COLLECTION)
        with self.assertRaisesRegex(IngestionError, "approved"):
            _assert_indexable(chunks, VOC_COLLECTION)

    def test_voc_not_ready_for_review_cannot_be_indexed(self):
        record = parse_record({"source_id": "case-001", "title": "Synthetic case", "text": "No personal data.", "document_version": "2026-01", "source_type": "voc", "case_status": "EXCLUDED", "allowed_use": "AGENT_REFERENCE_ONLY"}, "voc")
        chunks, _ = make_chunks(record, VOC_COLLECTION)
        with self.assertRaisesRegex(IngestionError, "READY_FOR_REVIEW"):
            _assert_indexable(chunks, VOC_COLLECTION)

    def test_rejects_collection_mismatch(self):
        record = parse_record({"source_id": "case-001", "title": "Synthetic case", "text": "Text", "document_version": "v1", "source_type": "voc"}, "voc")
        with self.assertRaises(IngestionError):
            make_chunks(record, OFFICIAL_COLLECTION)

    def test_chunks_are_bounded(self):
        chunks = chunk_text("A. " * 100, chunk_size=40, overlap=10)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk) <= 40 for chunk in chunks))

    def test_approved_official_chunk_carries_retrieval_filter_metadata(self):
        record = parse_record({"source_id": "faq-001", "document_id": "faq-001", "title": "Synthetic FAQ", "text": "Approved text.", "document_version": "2026-01", "source_type": "official", "category": "membership", "raw_status": "ACTIVE", "review_status": "APPROVED", "allowed_use": "DRAFT_ONLY", "doc_type": "FAQ", "authority_level": "OFFICIAL_FAQ", "business_domain": "GENERAL"}, "official")
        chunks, _ = make_chunks(record, OFFICIAL_COLLECTION)
        metadata = chunks[0].metadata
        self.assertEqual(metadata["knowledge_scope"], "official")
        self.assertTrue(metadata["is_active"])
        self.assertEqual(metadata["review_status"], "APPROVED")
        self.assertEqual(metadata["document_type"], "FAQ")
        self.assertEqual(metadata["category"], "MEMBERSHIP")

    def test_rejects_official_record_without_category(self):
        with self.assertRaisesRegex(IngestionError, "category"):
            parse_record(
                {
                    "source_id": "faq-001",
                    "title": "Synthetic FAQ",
                    "text": "Approved text.",
                    "document_version": "2026-01",
                    "source_type": "official",
                },
                "official",
            )


if __name__ == "__main__":
    unittest.main()
