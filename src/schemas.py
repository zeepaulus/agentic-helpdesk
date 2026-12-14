"""Tính năng 1: Schema Pydantic phân loại ý định & trích xuất thực thể (intent, order_id, phone)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

IntentType = Literal[
    "flight_search",
    "book_ticket",
    "booking_lookup",
    "change_ticket",
    "policy_inquiry",
    "out_of_scope",
]


class IntentClassification(BaseModel):
    """Schema đầu ra có cấu trúc cho bước phân loại ý định khách hàng Vietjet Air (Slide 80)."""

    intent: IntentType = Field(
        description=(
            "Nhóm ý định chính của khách hàng: "
            "'flight_search' (tìm chuyến bay/giá vé/ghế trống), "
            "'book_ticket' (đặt vé máy bay mới), "
            "'booking_lookup' (tra cứu đơn đặt vé / mã đặt chỗ PNR), "
            "'change_ticket' (đổi vé / đổi chuyến bay), "
            "'policy_inquiry' (hỏi chính sách hành lý, phí đổi/hoàn vé, thủ tục check-in), "
            "hoặc 'out_of_scope' (ngoài phạm vi hỗ trợ của Vietjet Air)."
        )
    )
    order_id: str | None = Field(
        default=None,
        description=(
            "Mã đơn đặt vé / mã đặt chỗ PNR Vietjet Air gồm 6 ký tự chữ và số bắt đầu bằng VJ "
            "(ví dụ: VJ8A2K, VJ5M9P). Trả về null nếu khách hàng không cung cấp."
        ),
    )
    phone: str | None = Field(
        default=None,
        description=(
            "Số điện thoại khách hàng cung cấp trong tin nhắn (ví dụ: 0901234567). "
            "Trả về null nếu khách hàng không cung cấp."
        ),
    )


CLASSIFY_SYSTEM_PROMPT = (
    "Bạn là bộ phân loại ý định cho hệ thống Helpdesk AI của Vietjet Air.\n"
    "Hãy phân loại tin nhắn khách hàng và trích xuất thông tin ra JSON hợp lệ.\n"
    "Các giá trị intent hợp lệ gồm đúng 6 nhãn:\n"
    "- flight_search: Tìm chuyến bay, kiểm tra giờ bay, giá vé và số ghế trống\n"
    "- book_ticket: Yêu cầu đặt vé máy bay mới\n"
    "- booking_lookup: Tra cứu thông tin đơn đặt vé theo mã đặt chỗ PNR hoặc SĐT\n"
    "- change_ticket: Yêu cầu đổi vé, đổi ngày/giờ hoặc đổi chuyến bay\n"
    "- policy_inquiry: Hỏi chính sách hành lý, phí đổi/hoàn vé, thủ tục check-in\n"
    "- out_of_scope: Câu hỏi nằm ngoài phạm vi hỗ trợ của Vietjet Air\n"
    "Lưu ý: Nếu tin nhắn vừa nhờ kiểm tra mã PNR vừa yêu cầu đổi vé/đổi chuyến, chọn 'change_ticket'. "
    "Nếu tin nhắn vừa tìm chuyến vừa yêu cầu đặt vé, chọn 'book_ticket'.\n"
    "Chỉ trả về duy nhất một JSON object khớp schema: "
    '{"intent": ..., "order_id": ..., "phone": ...}.'
)


def _strip_code_fence(text: str) -> str:
    """Loại bỏ block <think>...</think> và markdown code fence nếu model bọc JSON."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _format_validation_error(exc: ValidationError) -> str:
    """Tóm tắt lỗi Pydantic ngắn gọn để gửi phản hồi cho vòng retry."""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", ())) or "json"
        parts.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return "; ".join(parts)


def classify_intent(
    user_message: str,
    llm_client: Any,
    max_retries: int = 2,
) -> tuple[IntentClassification, list[str]]:
    """Phân loại ý định với Pydantic validation + retry gửi ngược lỗi schema (Demo 1.1)."""
    schema = IntentClassification.model_json_schema()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    trace: list[str] = []
    last_error = ""

    for attempt in range(1, max_retries + 2):
        raw_reply = llm_client.classify(
            messages,
            json_schema=schema,
            user_message=user_message,
            attempt=attempt,
        )
        candidate = _strip_code_fence(raw_reply)
        try:
            parsed = IntentClassification.model_validate_json(candidate)
            trace.append(
                f"[Intent attempt {attempt}] VALID -> {parsed.model_dump_json(ensure_ascii=False)}"
            )
            return parsed, trace
        except ValidationError as exc:
            last_error = _format_validation_error(exc)
            trace.append(
                f"[Intent attempt {attempt}] INVALID JSON/SCHEMA -> {exc.error_count()} lỗi ({last_error}), gửi retry..."
            )
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Validation error: {last_error}. "
                        "Return ONLY valid JSON matching the schema: "
                        '{"intent": ..., "order_id": ..., "phone": ...}.'
                    ),
                }
            )

    raise ValueError(f"Không thể phân loại ý định hợp lệ sau {max_retries + 1} lần thử: {last_error}")
