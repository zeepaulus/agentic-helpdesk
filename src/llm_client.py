"""LLM Client thống nhất cho chế độ Offline Mock và Model thật (Local Qwen27B / OpenRouter)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any


def load_env_file(env_path: Path | None = None) -> None:
    """Đọc file .env đơn giản vào os.environ (không ghi đè biến đã có sẵn)."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


class OpenAICompatibleLLMClient:
    """Client kết nối OpenAI-compatible API (Local Qwen27B vLLM/Ollama/LM Studio hoặc OpenRouter)."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        from openai import OpenAI

        load_env_file()
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY") or "local-key"
        self.model = model or os.getenv("LLM_MODEL", "Qwen27B")
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    @property
    def mode_label(self) -> str:
        return f"REAL ({self.model} @ {self.base_url})"

    def classify(self, messages: list[dict[str, Any]], **_: Any) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0,
        )
        msg = resp.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": parsed_args,
                    }
                )
        return {"content": msg.content or "", "tool_calls": tool_calls}


class MockLLMClient:
    """Model giả lập chạy offline, mô phỏng đầy đủ Structured Output, Tool Calling và Loop Failure Mode."""

    def __init__(self, simulate_stuck_on_not_found: bool = True) -> None:
        self.simulate_stuck_on_not_found = simulate_stuck_on_not_found
        self._call_counter = 0

    @property
    def mode_label(self) -> str:
        return "OFFLINE MOCK (giả lập không cần API key)"

    def _next_call_id(self) -> str:
        self._call_counter += 1
        return f"mock_call_{self._call_counter}"

    def classify(
        self,
        messages: list[dict[str, Any]],
        user_message: str = "",
        attempt: int = 1,
    ) -> str:
        text = user_message or next(
            (m["content"] for m in messages if m["role"] == "user"), ""
        )
        order_match = re.search(r"\bNG-\d{4}\b", text, flags=re.IGNORECASE)
        phone_match = re.search(r"\b0\d{9,10}\b", text)
        order_id = order_match.group(0).upper() if order_match else None
        phone = phone_match.group(0) if phone_match else None

        lower = text.lower()
        product_query: str | None = None
        if "alpine pro" in lower:
            product_query = "Áo khoác Alpine Pro"
        elif "treklite" in lower:
            product_query = "Balo TrekLite 35L"
        elif "summit" in lower:
            product_query = "Lều Summit 2P"

        # Minh hoạ cơ chế Pydantic validate + retry ở lần thử đầu cho câu hỏi có từ "NG-1001"
        if order_id == "NG-1001" and attempt == 1:
            return json.dumps(
                {
                    "intent": "check_order_invalid_enum",
                    "order_id": order_id,
                    "phone": phone,
                },
                ensure_ascii=False,
            )

        if order_id or "đơn hàng" in lower or "đơn " in lower:
            intent = "order_tracking"
            reason = "Khách hỏi trạng thái đơn hàng" + (
                " kèm kiểm tra tồn kho đổi size." if "còn hàng" in lower else "."
            )
        elif "còn hàng" in lower or "tồn kho" in lower or "giá bao nhiêu" in lower:
            intent = "inventory_check"
            reason = "Khách hỏi tình trạng tồn kho và giá sản phẩm."
        elif "đổi" in lower or "trả hàng" in lower or "hoàn tiền" in lower:
            intent = "return_exchange"
            reason = "Khách muốn đổi hoặc trả hàng."
        elif "bảo hành" in lower or "chính sách" in lower:
            intent = "policy_inquiry"
            reason = "Khách hỏi về chính sách của cửa hàng."
        elif "khiếu nại" in lower or "thiếu" in lower or "hỏng" in lower:
            intent = "complaint_ticket"
            reason = "Khách phản ánh sự cố đơn hàng cần hỗ trợ."
        else:
            intent = "out_of_scope"
            reason = "Yêu cầu không thuộc 5 nhóm hỗ trợ chính của NovaGear Outdoor."

        return json.dumps(
            {
                "intent": intent,
                "order_id": order_id,
                "phone": phone,
                "product_query": product_query,
                "reason": reason,
            },
            ensure_ascii=False,
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        del tools
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        lower = user_msg.lower()

        # Thu thập các observation đã có trong lịch sử
        tool_results: list[tuple[str, dict[str, Any]]] = []
        called_names: list[str] = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    called_names.append(tc["name"])
            elif m["role"] == "tool":
                try:
                    payload = json.loads(m["content"])
                except json.JSONDecodeError:
                    payload = {"raw": m["content"]}
                tool_results.append((m.get("name", ""), payload))

        order_match = re.search(r"\bNG-\d{4}\b", user_msg, flags=re.IGNORECASE)
        phone_match = re.search(r"\b0\d{9,10}\b", user_msg)
        order_id = order_match.group(0).upper() if order_match else None
        phone = phone_match.group(0) if phone_match else None

        needs_order = bool(order_id or phone or "đơn hàng" in lower)
        needs_inventory = any(
            kw in lower for kw in ("còn hàng", "tồn kho", "size l", "giá bao nhiêu", "treklite", "alpine pro", "summit")
        )

        # Bước 1: Nếu cần tra đơn và chưa gọi lookup_order
        if needs_order and "lookup_order" not in called_names:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": self._next_call_id(),
                        "name": "lookup_order",
                        "args": {"order_id": order_id, "phone": phone},
                    }
                ],
            }

        # Nếu lookup_order trả về không tìm thấy -> mô phỏng model bị kẹt lặp lại giống Demo 1.4 (s1_04)
        last_order_result = next(
            (res for name, res in reversed(tool_results) if name == "lookup_order"),
            None,
        )
        if (
            self.simulate_stuck_on_not_found
            and last_order_result is not None
            and not last_order_result.get("found")
        ):
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": self._next_call_id(),
                        "name": "lookup_order",
                        "args": {"order_id": order_id, "phone": phone},
                    }
                ],
            }

        # Bước 2: Nếu cần tra tồn kho và chưa gọi check_inventory
        if needs_inventory and "check_inventory" not in called_names:
            if "alpine pro" in lower:
                args = {
                    "product_name": "Áo khoác Alpine Pro",
                    "size": "L" if "size l" in lower else None,
                    "color": "Xanh rêu" if "xanh rêu" in lower else None,
                }
            elif "treklite" in lower:
                args = {
                    "product_name": "Balo TrekLite 35L",
                    "size": None,
                    "color": "Đen" if "đen" in lower else None,
                }
            elif "summit" in lower:
                args = {"product_name": "Lều Summit 2P", "size": None, "color": None}
            else:
                args = {"product_name": user_msg, "size": None, "color": None}
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": self._next_call_id(),
                        "name": "check_inventory",
                        "args": args,
                    }
                ],
            }

        # Bước cuối: Tổng hợp câu trả lời từ các observation đã quan sát được
        parts: list[str] = ["Chào bạn, NovaGear Outdoor xin gửi thông tin tra cứu:"]
        if last_order_result and last_order_result.get("found"):
            o = last_order_result["orders"][0]
            parts.append(
                f"- Đơn hàng **{o['order_id']}** ({o['customer_name']}): {o['status_vi']}. "
                f"Đơn vị vận chuyển: {o['carrier']} (mã vận đơn: {o['tracking_code'] or 'chưa cấp'}), "
                f"dự kiến giao: {o['estimated_delivery']}."
            )

        last_inv_result = next(
            (res for name, res in reversed(tool_results) if name == "check_inventory"),
            None,
        )
        if last_inv_result and last_inv_result.get("found"):
            for item in last_inv_result["items"]:
                status_txt = f"còn {item['stock']} sản phẩm" if item["in_stock"] else "hết hàng"
                parts.append(
                    f"- Sản phẩm **{item['product_name']}** (Size {item['size']}, màu {item['color']}): "
                    f"{status_txt} tại kho {item['warehouse']}, giá {item['price_vnd']:,} VND."
                )
        elif last_inv_result and not last_inv_result.get("found"):
            parts.append(f"- Tồn kho: {last_inv_result.get('hint', 'Không tìm thấy sản phẩm phù hợp.')}")

        if len(parts) == 1:
            parts.append("Hiện mình chưa có đủ dữ liệu tra cứu, bạn vui lòng cung cấp mã đơn hoặc tên sản phẩm nhé.")

        return {"content": "\n".join(parts), "tool_calls": []}
