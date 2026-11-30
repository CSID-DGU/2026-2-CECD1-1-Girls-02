from __future__ import annotations

import unittest

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.ai.context import ContextBuildResult
from app.ai.models import DraftAction, DraftResult, Evidence, EvidenceKind, GenerationEvent, GenerationStatus
from app.ai.service import InquiryAiCommand, InquiryAiService
from app.core.errors import AppError, ErrorCode
from app.db.base import Base
from app.db.models import AiGenerationLog, AnswerDraft, Inquiry, InquiryStatus


class FakeGraph:
    def __init__(self, result: DraftResult) -> None:
        self.result = result
        self.calls: list[dict[str, object]] = []

    def invoke(self, input: dict[str, object]) -> dict[str, object]:
        self.calls.append(input)
        return {"result": self.result}


def _result(action: DraftAction) -> DraftResult:
    is_draft = action is DraftAction.DRAFT_FOR_REVIEW
    return DraftResult(
        action=action,
        draft_text="검토용 답변 초안" if is_draft else None,
        escalation_reason=None if is_draft else "공식 근거가 부족합니다.",
        cited_source_ids=["faq:2"] if is_draft else [],
        event=GenerationEvent(
            model="test-model",
            prompt_version="v1",
            official_source_ids=["faq:1", "faq:2"],
            voc_reference_ids=["case:1"],
            latency_ms=12,
            status=GenerationStatus.COMPLETED if is_draft else GenerationStatus.RULE_ESCALATED,
        ),
    )


class FakeGraphWithContext(FakeGraph):
    def invoke(self, input: dict[str, object]) -> dict[str, object]:
        self.calls.append(input)
        return {
            "result": self.result,
            "context": ContextBuildResult(
                official_evidence=[
                    Evidence("faq:1", "멤버십 등급 안내", "등급은 6개월 실적 기준입니다." * 20, EvidenceKind.OFFICIAL),
                    Evidence("faq:2", "멤버십 혜택", "등급별 할인 혜택이 있습니다.", EvidenceKind.OFFICIAL),
                ],
                selected_chunk_ids=["faq:1#0", "faq:2#0"],
                skipped_chunk_ids=[],
            ),
        }


class InquiryAiServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        engine = create_engine("sqlite+pysqlite:///:memory:")
        Base.metadata.create_all(engine)
        self.session: Session = sessionmaker(bind=engine, expire_on_commit=False)()
        with self.session.begin():
            inquiry = Inquiry(
                brand_id=1,
                category_id=1,
                title="멤버십 문의",
                content="혜택이 궁금합니다.",
                customer_name="Test Customer",
                receipt_token="receipt-test-1",
            )
            self.session.add(inquiry)
            self.session.flush()
            self.inquiry_id = inquiry.id

    def tearDown(self) -> None:
        self.session.close()

    def test_saves_draft_status_log_and_sources_without_personal_fields_in_agent_input(self) -> None:
        graph = FakeGraph(_result(DraftAction.DRAFT_FOR_REVIEW))
        result = InquiryAiService(self.session, graph).generate_draft(
            InquiryAiCommand(self.inquiry_id)
        )

        inquiry = self.session.get(Inquiry, self.inquiry_id)
        draft = self.session.scalar(select(AnswerDraft))
        log = self.session.scalar(select(AiGenerationLog))

        self.assertIs(result.action, DraftAction.DRAFT_FOR_REVIEW)
        self.assertIs(inquiry.status, InquiryStatus.PENDING_REVIEW)
        self.assertEqual(draft.ai_draft_text, "검토용 답변 초안")
        self.assertIsNone(draft.escalation_reason)
        self.assertEqual(log.model, "test-model")
        self.assertEqual([(item.source_id, item.kind, item.cited) for item in log.sources], [
            ("faq:1", EvidenceKind.OFFICIAL, False),
            ("faq:2", EvidenceKind.OFFICIAL, True),
            ("case:1", EvidenceKind.VOC_REFERENCE, False),
        ])
        self.assertIn("멤버십 문의", graph.calls[0]["inquiry_text"])
        

    def test_saves_source_title_and_excerpt_from_graph_context(self) -> None:
        graph = FakeGraphWithContext(_result(DraftAction.DRAFT_FOR_REVIEW))
        InquiryAiService(self.session, graph).generate_draft(InquiryAiCommand(self.inquiry_id))

        log = self.session.scalar(select(AiGenerationLog))
        by_id = {item.source_id: item for item in log.sources}
        self.assertEqual(by_id["faq:2"].document_id, "faq:2")
        self.assertEqual(by_id["faq:2"].title, "멤버십 혜택")
        self.assertEqual(by_id["faq:2"].excerpt, "등급별 할인 혜택이 있습니다.")
        self.assertEqual(len(by_id["faq:1"].excerpt), 200)
        self.assertIsNone(by_id["case:1"].title)  # VOC 참고 근거는 상세 없음

    def test_marks_request_as_agent_draft_and_stores_scores_without_voc_text(self) -> None:
        class TracedGraph(FakeGraph):
            def invoke(self, input):
                self.calls.append(input)
                return {
                    "result": self.result,
                    "retrieval_trace": {
                        "official": {"hits": [{"chunk_id": "c1", "document_id": "faq:1", "score": 0.51}]},
                        "voc_fallback": {"hits": [{"chunk_id": "v1", "document_id": "case:1", "score": 0.66}]},
                    },
                }

        graph = TracedGraph(_result(DraftAction.DRAFT_FOR_REVIEW))
        InquiryAiService(self.session, graph).generate_draft(InquiryAiCommand(self.inquiry_id))

        log = self.session.scalar(select(AiGenerationLog))
        self.assertEqual(graph.calls[0]["request_purpose"], "INQUIRY_DRAFT")
        self.assertEqual(
            [(item.source_id, item.kind, item.score, item.excerpt) for item in log.sources],
            [
                ("faq:1", EvidenceKind.OFFICIAL, 0.51, None),
                ("faq:2", EvidenceKind.OFFICIAL, None, None),
                ("case:1", EvidenceKind.VOC_REFERENCE, 0.66, None),
            ],
        )

    def test_keeps_official_details_and_scores_together_without_voc_text(self) -> None:
        class ContextAndTraceGraph(FakeGraphWithContext):
            def invoke(self, input):
                state = super().invoke(input)
                state["retrieval_trace"] = {
                    "official": {"hits": [{"chunk_id": "faq:2#0", "document_id": "faq:2", "score": 0.62}]},
                    "voc_fallback": {"hits": [{"chunk_id": "case:1#0", "document_id": "case:1", "score": 0.66}]},
                }
                return state

        InquiryAiService(self.session, ContextAndTraceGraph(_result(DraftAction.DRAFT_FOR_REVIEW))).generate_draft(
            InquiryAiCommand(self.inquiry_id)
        )

        by_id = {item.source_id: item for item in self.session.scalar(select(AiGenerationLog)).sources}
        self.assertEqual((by_id["faq:2"].title, by_id["faq:2"].score), ("멤버십 혜택", 0.62))
        self.assertEqual(by_id["faq:2"].excerpt, "등급별 할인 혜택이 있습니다.")
        self.assertEqual((by_id["case:1"].title, by_id["case:1"].excerpt, by_id["case:1"].score), (None, None, 0.66))

    def test_saves_escalation_reason_and_status(self) -> None:
        result = InquiryAiService(self.session, FakeGraph(_result(DraftAction.ESCALATE))).generate_draft(
            InquiryAiCommand(self.inquiry_id)
        )

        inquiry = self.session.get(Inquiry, self.inquiry_id)
        draft = self.session.scalar(select(AnswerDraft))

        self.assertIs(result.action, DraftAction.ESCALATE)
        self.assertIs(inquiry.status, InquiryStatus.PENDING_REVIEW)
        self.assertIsNone(draft.ai_draft_text)
        self.assertEqual(draft.escalation_reason, "공식 근거가 부족합니다.")

    def test_rejects_an_inquiry_that_is_not_generating_before_calling_agent(self) -> None:
        inquiry = self.session.get(Inquiry, self.inquiry_id)
        inquiry.status = InquiryStatus.PENDING_REVIEW
        self.session.commit()
        graph = FakeGraph(_result(DraftAction.DRAFT_FOR_REVIEW))

        with self.assertRaises(AppError) as raised:
            InquiryAiService(self.session, graph).generate_draft(InquiryAiCommand(self.inquiry_id))

        self.assertIs(raised.exception.error_code, ErrorCode.CONFLICT)
        self.assertEqual(graph.calls, [])


if __name__ == "__main__":
    unittest.main()
