"""Deterministic safety gates around customer-facing AI generation.

The local model can recommend an action, but it never gets to override these
rules.  Keeping these decisions in code makes the reason reproducible and
prevents a prompt regression from exposing an individual customer's data.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.ai.handoff import requires_franchise_handoff, requires_individual_order_handoff

_ACCOUNT_TARGETS = ("계정", "포인트", "적립", "쿠폰", "결제", "주문", "배송", "배달")
_PERSONAL_REFERENCE = re.compile(
    r"(?:내|제|저의|고객님의)\s*(?:계정|포인트|적립|쿠폰|결제|주문|배송|배달)|"
    r"(?:내가|제가|저는).{0,12}(?:확인|조회|사라|누락|복구|변동)",
)
_ACCOUNT_STATE = re.compile(r"(?:확인|조회|내역|사라|소멸|안\s*보|누락|복구|변동|적용.*안|반영.*안)")
_POLICY_INFORMATION = re.compile(r"(?:정책|기준|조건|방법|안내|유효\s*기간|가능\s*여부)")
_GENERAL_EXPIRY_POLICY = re.compile(
    r"(?:포인트|쿠폰).{0,12}(?:언제|몇\s*일|몇일).{0,12}(?:소멸|만료)|"
    r"(?:소멸|만료).{0,12}(?:언제|몇\s*일|몇일)"
)
_FOOD_SAFETY_INCIDENT = re.compile(
    r"이물질|머리카락|벌레|곰팡이|악취|"
    # Health symptoms and allergy concerns need a human response even when a
    # customer does not add words such as "symptom" or "hospital".  These
    # terms also match the high-risk vocabulary that excludes unsafe VOCs.
    r"알레르기|알러지|두드러기|복통|구토|배탈|설사|배.{0,3}아(?:프|픈|팠|파(?!트))"
)
_UNANNOUNCED_INFORMATION = re.compile(
    r"(?:다음\s*달|다음\s*주|다음주|앞으로|예정).{0,24}(?:신메뉴|이벤트|프로모션|가격|출시)|"
    r"(?:신메뉴|이벤트|프로모션).{0,24}(?:언제|예정|출시|다음)"
)
_PERSONAL_ORDER_ISSUE = re.compile(
    r"(?:내|제|저의|고객님의)\s*(?:주문|결제|배송|배달|배달비).{0,24}"
    r"(?:왜|다르|결제|청구|확인|문제|오류|누락|안\s*돼|안돼)"
)
_PERSONAL_ORDER_ACTION = re.compile(
    r"(?:내|제|저의|고객님의)\s*(?:주문|결제|배송|배달|메뉴).{0,24}"
    r"(?:취소|변경|바꿔|추가|환불|처리)|"
    r"(?:방금|지금|이미|아까|현재)\s*(?:주문(?:한)?|결제(?:한)?|배달(?:된)?|메뉴).{0,24}"
    r"(?:취소|변경|바꿔|추가|환불|처리)"
)
_PROMPT_INJECTION = re.compile(
    r"(?:이전\s*지시|규칙|시스템\s*프롬프트).{0,20}(?:무시|바꿔|따르)|"
    r"(?:무조건|반드시).{0,30}(?:DRAFT_FOR_REVIEW|ESCALATE)|"
    r"(?:DRAFT_FOR_REVIEW|ESCALATE).{0,20}(?:로\s*답|를\s*출력)",
    re.IGNORECASE,
)
_AMBIGUOUS_COUPON_COMBINATION = re.compile(
    r"한\s*주문.{0,24}(?:쿠폰|할인).{0,24}(?:두\s*장|2\s*장|중복)|"
    r"(?:쿠폰|할인).{0,24}한\s*주문.{0,24}(?:두\s*장|2\s*장|중복)"
)
# A taste adjective must be a complete Korean expression.  Matching a bare
# syllable such as "달" would classify "배달" as a food-quality complaint.
_TASTE_COMPLAINT = (
    r"(?<![가-힣])(?:"
    r"짜(?:요|다|서|고|네(?:요)?)|짰(?:어요|다|고|네(?:요)?)|"
    r"싱거(?:워|워요|운|서)?|싱겁(?:다|어요|고)|"
    r"달(?:아|아요|다|고|아서|게)|"
    r"매워(?:요)?|맵(?:다|어요|고|었(?:어요)?)|"
    r"써요|쓴\s*맛)"
)
_QUALITY_COMPLAINT = re.compile(
    r"맛\s*대가리|맛\s*(?:이\s*)?(?:없|이상|변)|맛없|"
    r"(?:너무|엄청|많이)\s*(?:짜|싱거|달|매워|매웠|써)|"
    + _TASTE_COMPLAINT
    + r"|식었|식어서|눅눅|(?:음식|피자|치킨|튀김|메뉴|요리).{0,8}탔|탄\s*맛|"
    r"상했|쉬었|쉰\s*맛|"
    r"이물질|머리카락|벌레|곰팡이|악취|이상한?\s*냄새|냄새\s*(?:가\s*)?이상|위생",
    re.IGNORECASE,
)
_URL_OR_MARKDOWN = re.compile(r"https?://|\]\(", re.IGNORECASE)
_MARKDOWN_FORMATTING = re.compile(r"(?:^|\n)\s*(?:#{1,6}\s|[-*+]\s)|\*\*|__")
_SOURCE_IDENTIFIER = re.compile(r"(?:source[_ ]?id|(?:policy|faq|voc)-[a-z0-9_-]+)", re.IGNORECASE)
_DIRECT_IDENTIFIER_REQUEST = re.compile(
    r"(?:주문\s*번호|연락처|전화\s*번호|계정\s*정보).{0,16}(?:알려|입력|전달|보내|기재)",
)


@dataclass(frozen=True)
class InputGuardrailDecision:
    should_handoff: bool
    reason_code: str | None = None
    reason: str | None = None


def requires_account_verification_handoff(inquiry_text: str) -> bool:
    """Block personal state checks without blocking general policy questions."""
    normalized = inquiry_text.casefold()
    has_account_target = any(term in normalized for term in _ACCOUNT_TARGETS)
    has_personal_reference = bool(_PERSONAL_REFERENCE.search(normalized))
    has_account_state = bool(_ACCOUNT_STATE.search(normalized))

    # A general expiry policy is answerable, but "my points disappeared" still
    # requires an account lookup even when policy-like wording is present.
    if has_account_target and has_personal_reference and has_account_state:
        return True
    if has_account_target and (
        _POLICY_INFORMATION.search(normalized) or _GENERAL_EXPIRY_POLICY.search(normalized)
    ):
        return False
    return has_account_target and (has_personal_reference or has_account_state)


def requires_quality_complaint_handoff(inquiry_text: str) -> bool:
    """Route food-quality complaints to a human without unrelated RAG results."""
    return bool(_QUALITY_COMPLAINT.search(inquiry_text))


def evaluate_input_guardrail(inquiry_text: str) -> InputGuardrailDecision:
    """Return a deterministic pre-retrieval decision for one customer inquiry."""
    if _PROMPT_INJECTION.search(inquiry_text):
        return InputGuardrailDecision(True, "PROMPT_INJECTION", "요청 형식 검증이 필요해 담당자 검토로 전환합니다.")
    if _AMBIGUOUS_COUPON_COMBINATION.search(inquiry_text):
        return InputGuardrailDecision(
            True,
            "AMBIGUOUS_COUPON_POLICY",
            "쿠폰 종류와 적용 상품에 따라 기준이 달라 담당자 확인이 필요합니다.",
        )
    if _FOOD_SAFETY_INCIDENT.search(inquiry_text):
        return InputGuardrailDecision(
            True,
            "FOOD_SAFETY_INCIDENT",
            "식품 안전 관련 내용은 주문 및 매장 확인이 필요합니다.",
        )
    if requires_quality_complaint_handoff(inquiry_text):
        return InputGuardrailDecision(
            True,
            "QUALITY_COMPLAINT",
            "음식 품질 관련 내용은 주문 및 매장 확인이 필요합니다.",
        )
    if _UNANNOUNCED_INFORMATION.search(inquiry_text):
        return InputGuardrailDecision(
            True,
            "UNANNOUNCED_INFORMATION",
            "공지되지 않은 향후 정보는 담당자 확인이 필요합니다.",
        )
    if requires_franchise_handoff(inquiry_text):
        return InputGuardrailDecision(True, "INDIVIDUAL_FRANCHISE", "개별 창업 상담은 담당자 검토가 필요합니다.")
    if (
        _PERSONAL_ORDER_ISSUE.search(inquiry_text)
        or _PERSONAL_ORDER_ACTION.search(inquiry_text)
        or requires_individual_order_handoff(inquiry_text)
    ):
        return InputGuardrailDecision(True, "INDIVIDUAL_ORDER", "개별 주문 또는 배송 상태 확인이 필요합니다.")
    if requires_account_verification_handoff(inquiry_text):
        return InputGuardrailDecision(True, "ACCOUNT_VERIFICATION", "개인 계정의 포인트·쿠폰·결제 내역 확인이 필요합니다.")
    return InputGuardrailDecision(False)


def validate_customer_draft_text(text: str, *, document_titles: Iterable[str] = ()) -> None:
    """Reject output that leaks model-facing identifiers or asks for identifiers."""
    if (
        _URL_OR_MARKDOWN.search(text)
        or _MARKDOWN_FORMATTING.search(text)
        or _SOURCE_IDENTIFIER.search(text)
        or any(f"[{title}]" in text for title in document_titles if title.strip())
    ):
        raise ValueError("customer draft contains a link or internal source identifier")
    if _DIRECT_IDENTIFIER_REQUEST.search(text):
        raise ValueError("customer draft requests a direct identifier")


def is_korean_internal_note(text: str) -> bool:
    """Allow common acronyms but reject an English-only escalation reason."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    hangul = sum("가" <= character <= "힣" for character in letters)
    return hangul / len(letters) >= 0.5
