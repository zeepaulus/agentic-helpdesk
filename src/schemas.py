"""Tính năng 1: Schema Pydantic phân loại ý định & trích xuất thực thể (intent, order_id, phone)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

IntentType = Literal[
    "order_tracking",
    "inventory_check",
    "return_exchange",
    "policy_inquiry",
    "complaint_ticket",
    "out_of_scope",
]


class IntentClassification(BaseModel):
    """Schema đầu ra có cấu trúc cho bước phân loại ý định khách hàng."""

    intent: IntentType = Field(
        description=(
            "Loại yêu cầu chính của khách hàng: "
            "order_tracking (tra đơn), inventory_check (tra tồn kho), "
            "return_exchange (đổi trả/hoàn tiền), policy_inquiry (hỏi chính sách), "
            "complaint_ticket (khiếu nại/tạo ticket), out_of_scope (ngoài phạm vi)."
        )
    )
    order_id: str | None = Field(
        default=None,
        description="Mã đơn hàng nếu có trong câu hỏi (ví dụ: NG-1001). Nếu không có, trả null.",
    )
    phone: str | None = Field(
        default=None,
        description="Số điện thoại khách hàng nếu có (ví dụ: 0901234567). Nếu không có, trả null.",
    )
    product_query: str | None = Field(
        default=None,
        description="Tên sản phẩm / size / màu khách nhắc tới nếu có. Nếu không có, trả null.",
    )
    reason: str = Field(
        description="Giải thích ngắn gọn lý do phân loại dựa trên nội dung khách gửi."
    )


def _strip_code_fence(text: str) -> str:
    """Loại bỏ markdown code fence nếu model bọc JSON trong ```json ... ```."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def classify_intent(
    user_message: str,
    llm_client: Any,
    max_retries: int = 2,
) -> tuple[IntentClassification, list[str]]:
    """Phân loại ý định với Pydantic validation + retry gửi ngược lỗi schema (Demo 1.1)."""
    schema_json = json.dumps(
        IntentClassification.model_json_schema(), ensure_ascii=False, indent=2
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "Bạn là bộ phân loại ý định cho Helpdesk của NovaGear Outdoor.\n"
                "Chỉ trả về DUY NHẤT một JSON object hợp lệ tuân theo JSON Schema sau, "
                "không thêm văn bản ngoài JSON:\n"
                f"{schema_json}"
            ),
        },
        {"role": "user", "content": user_message},
    ]

    trace: list[str] = []
    last_error = ""

    for attempt in range(1, max_retries + 2):
        raw_reply = llm_client.classify(messages, user_message=user_message, attempt=attempt)
        candidate = _strip_code_fence(raw_reply)
        try:
            parsed = IntentClassification.model_validate_json(candidate)
            trace.append(
                f"[Intent attempt {attempt}] VALID -> {parsed.model_dump_json(ensure_ascii=False)}"
            )
            return parsed, trace
        except ValidationError as exc:
            last_error = str(exc)
            trace.append(
                f"[Intent attempt {attempt}] INVALID JSON/SCHEMA -> {exc.error_count()} lỗi, gửi retry..."
            )
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Output trước không hợp lệ theo schema Pydantic:\n"
                        f"{last_error}\n"
                        "Hãy trả lại CHỈ một JSON hợp lệ đúng schema đã cung cấp."
                    ),
                }
            )

    raise ValueError(f"Không thể phân loại ý định hợp lệ sau {max_retries + 1} lần thử: {last_error}")
