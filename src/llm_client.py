"""LLM Client thống nhất cho chế độ Offline Mock và Real API (FIT-AI HCMUS / OpenRouter / OpenAI)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "Qwen-27B"
DEFAULT_FITAI_BASE_URL = "https://api-fit.hcmus.edu.vn/v1"

_PLACEHOLDER_KEYS = {
    "",
    "sk-your-fitai-api-key-here",
    "your-api-key-here",
    "your-local-api-key",
    "sk-or-v1-your-key-here",
    "sk-your-openai-key-here",
}


def load_env_file(env_path: Path | None = None) -> None:
    """Nạp biến môi trường từ .env (ưu tiên python-dotenv nếu có, fallback parser tích hợp)."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _clean_key(val: str | None) -> str | None:
    if not val:
        return None
    stripped = val.strip()
    return None if stripped in _PLACEHOLDER_KEYS else stripped


def strip_thinking_tags(text: str) -> str:
    """Loại bỏ block <think>...</think> nếu model reasoning sinh ra trước câu trả lời."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def resolve_real_config(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str | None, str, str]:
    """Xác định (base_url, api_key, model) tương thích cả chuẩn FIT-AI reference lẫn cấu hình chung."""
    load_env_file()

    resolved_model = (
        model
        or os.getenv("VIETJET_MODEL")
        or os.getenv("FITAI_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("KEYCRAFT_MODEL")
        or os.getenv("DEMO_MODEL")
        or DEFAULT_MODEL
    )

    if _clean_key(api_key):
        resolved_url = (
            base_url
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, _clean_key(api_key) or "", resolved_model

    fitai_key = _clean_key(os.getenv("FITAI_API_KEY") or os.getenv("FIT_API_KEY"))
    if fitai_key:
        resolved_url = (
            base_url
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, fitai_key, resolved_model

    llm_key = _clean_key(os.getenv("LLM_API_KEY"))
    if llm_key:
        resolved_url = (
            base_url
            or os.getenv("LLM_BASE_URL")
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_FITAI_BASE_URL
        )
        return resolved_url, llm_key, resolved_model

    openrouter_key = _clean_key(os.getenv("OPENROUTER_API_KEY"))
    if openrouter_key:
        resolved_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://openrouter.ai/api/v1"
        )
        return resolved_url, openrouter_key, resolved_model

    openai_key = _clean_key(os.getenv("OPENAI_API_KEY"))
    if openai_key:
        resolved_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("LLM_BASE_URL")
        return resolved_url, openai_key, resolved_model

    raise RuntimeError(
        "Thiếu API key hợp lệ cho chế độ --real. Hãy sao chép .env.example thành .env "
        "và điền FITAI_API_KEY (hoặc OPENROUTER_API_KEY / OPENAI_API_KEY / LLM_API_KEY)."
    )


class OpenAICompatibleLLMClient:
    """Client kết nối FIT-AI HCMUS (Qwen-27B), OpenRouter, OpenAI hoặc Local vLLM/Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.base_url, self.api_key, self.model = resolve_real_config(
            base_url=base_url,
            api_key=api_key,
            model=model,
        )
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    @property
    def mode_label(self) -> str:
        target = self.base_url or "https://api.openai.com/v1"
        return f"REAL ({self.model} @ {target})"

    def classify(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        **_: Any,
    ) -> str:
        from openai import BadRequestError

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if json_schema is not None:
            try:
                resp = self.client.chat.completions.create(
                    **kwargs,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "intent_classification",
                            "schema": json_schema,
                        },
                    },
                )
                return strip_thinking_tags(resp.choices[0].message.content or "")
            except BadRequestError:
                # Fallback về prompt-only nếu endpoint không hỗ trợ response_format=json_schema
                pass

        resp = self.client.chat.completions.create(**kwargs)
        return strip_thinking_tags(resp.choices[0].message.content or "")

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
        }
        if tools:
            kwargs["tools"] = tools

        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        tool_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                raw_args = tc.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
                tool_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "args": parsed_args,
                    }
                )
        clean_content = strip_thinking_tags(msg.content) if msg.content else None
        return {"content": clean_content, "tool_calls": tool_calls}


def _extract_entities(text: str) -> dict[str, str | None]:
    """Trích xuất thực thể cơ bản (PNR, SĐT, số hiệu chuyến bay, ngày bay, chặng bay, tên khách)."""
    pnr_match = re.search(r"\bVJ[A-Z0-9]{4}\b", text, flags=re.IGNORECASE)
    flight_match = re.search(r"\bVJ\d{3}\b", text, flags=re.IGNORECASE)
    phone_match = re.search(r"\b0\d{9,10}\b", text)
    date_match = re.search(r"\b202\d-\d{2}-\d{2}\b", text)

    pnr = pnr_match.group(0).upper() if pnr_match else None
    flight_id = flight_match.group(0).upper() if flight_match else None
    phone = phone_match.group(0) if phone_match else None
    date = date_match.group(0) if date_match else None

    city_patterns = [
        ("SGN", r"(?:\bsgn\b|tp\.?\s*hcm|tphcm|hồ chí minh|sài gòn)"),
        ("HAN", r"(?:\bhan\b|hà nội|hanoi)"),
        ("DAD", r"(?:\bdad\b|đà nẵng|danang)"),
    ]
    found_cities: list[tuple[int, str]] = []
    for code, pat in city_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            found_cities.append((m.start(), code))
    found_cities.sort(key=lambda item: item[0])

    origin = found_cities[0][1] if len(found_cities) >= 1 else None
    destination = found_cities[1][1] if len(found_cities) >= 2 else None

    name_match = re.search(
        r"(?:tên|hành khách|cho)\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+){1,3})",
        text,
    )
    passenger_name = name_match.group(1).strip() if name_match else None

    lower = text.lower()
    fare_class: str | None = None
    if "skyboss" in lower:
        fare_class = "SkyBoss"
    elif "deluxe" in lower:
        fare_class = "Deluxe"
    elif "eco" in lower:
        fare_class = "Eco"

    return {
        "pnr": pnr,
        "flight_id": flight_id,
        "phone": phone,
        "date": date,
        "origin": origin,
        "destination": destination,
        "passenger_name": passenger_name,
        "fare_class": fare_class,
    }


class MockLLMClient:
    """Model giả lập chạy offline cho Vietjet Air, mô phỏng Structured Output, Tool Calling & Loop Detector."""

    def __init__(self, simulate_stuck_on_not_found: bool = True) -> None:
        self.simulate_stuck_on_not_found = simulate_stuck_on_not_found
        self._call_counter = 0

    @property
    def mode_label(self) -> str:
        return "OFFLINE (Mock LLM)"

    def _next_call_id(self) -> str:
        self._call_counter += 1
        return f"mock_call_{self._call_counter}"

    def classify(
        self,
        messages: list[dict[str, Any]],
        user_message: str = "",
        attempt: int = 1,
        **_: Any,
    ) -> str:
        text = user_message or next(
            (m["content"] for m in messages if m["role"] == "user"), ""
        )
        ent = _extract_entities(text)
        lower = text.lower()

        # Minh hoạ cơ chế Pydantic validate + retry ở lần thử đầu cho mã đặt chỗ VJ8A2K
        if ent["pnr"] == "VJ8A2K" and attempt == 1:
            return json.dumps(
                {
                    "intent": "reschedule_flight_invalid_enum",
                    "order_id": ent["pnr"],
                    "phone": ent["phone"],
                },
                ensure_ascii=False,
            )

        if any(kw in lower for kw in ("đổi vé", "đổi chuyến", "đổi sang", "dời chuyến")):
            intent = "change_ticket"
        elif any(kw in lower for kw in ("đặt vé", "mua vé", "đặt giúp", "đặt luôn", "book")):
            intent = "book_ticket"
        elif ent["pnr"] or any(kw in lower for kw in ("mã đặt chỗ", "pnr", "kiểm tra vé", "tra cứu vé")):
            intent = "booking_lookup"
        elif any(kw in lower for kw in ("tìm chuyến", "chuyến bay", "giá vé", "còn ghế", "còn chỗ")):
            intent = "flight_search"
        elif any(kw in lower for kw in ("hành lý", "chính sách", "check-in", "phí đổi", "hoàn vé")):
            intent = "policy_inquiry"
        else:
            intent = "out_of_scope"

        return json.dumps(
            {
                "intent": intent,
                "order_id": ent["pnr"],
                "phone": ent["phone"],
            },
            ensure_ascii=False,
        )

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        del tools
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        lower = user_msg.lower()
        ent = _extract_entities(user_msg)

        # Ánh xạ tool_call_id -> tool_name từ chuẩn OpenAI assistant message
        call_id_to_name: dict[str, str] = {}
        called_names: list[str] = []
        tool_results: list[tuple[str, dict[str, Any]]] = []

        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn_name = tc.get("function", {}).get("name") or tc.get("name", "")
                    call_id_to_name[tc["id"]] = fn_name
                    called_names.append(fn_name)
            elif m["role"] == "tool":
                try:
                    payload = json.loads(m["content"])
                except json.JSONDecodeError:
                    payload = {"raw": m["content"]}
                fn_name = call_id_to_name.get(m.get("tool_call_id", ""), "")
                tool_results.append((fn_name, payload))

        wants_change = any(kw in lower for kw in ("đổi vé", "đổi chuyến", "đổi sang", "dời chuyến"))
        wants_book = any(kw in lower for kw in ("đặt vé", "mua vé", "đặt giúp", "đặt luôn", "book"))
        wants_lookup = bool(ent["pnr"] or "mã đặt chỗ" in lower or "pnr" in lower or wants_change)
        wants_search = bool(
            (ent["origin"] and ent["destination"])
            or wants_book
            or "tìm chuyến" in lower
            or "chuyến bay" in lower
        )

        last_lookup = next((res for name, res in reversed(tool_results) if name == "lookup_booking"), None)
        last_search = next((res for name, res in reversed(tool_results) if name == "search_flights"), None)
        last_book = next((res for name, res in reversed(tool_results) if name == "book_flight"), None)
        last_change = next((res for name, res in reversed(tool_results) if name == "change_flight"), None)

        # Bước 1: Tra cứu mã đặt chỗ nếu khách hỏi/đổi vé theo PNR
        if wants_lookup and "lookup_booking" not in called_names:
            args: dict[str, Any] = {}
            if ent["pnr"]:
                args["pnr"] = ent["pnr"]
            if ent["phone"]:
                args["phone"] = ent["phone"]
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": self._next_call_id(),
                        "name": "lookup_booking",
                        "args": args,
                    }
                ],
            }

        # Nếu lookup_booking trả về không tìm thấy -> mô phỏng model lặp lại để kích hoạt LoopDetector (s1_04)
        if (
            self.simulate_stuck_on_not_found
            and last_lookup is not None
            and not last_lookup.get("ok")
        ):
            args = {}
            if ent["pnr"]:
                args["pnr"] = ent["pnr"]
            if ent["phone"]:
                args["phone"] = ent["phone"]
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": self._next_call_id(),
                        "name": "lookup_booking",
                        "args": args,
                    }
                ],
            }

        # Bước 2: Tìm chuyến bay
        if (wants_search or (wants_change and last_lookup and last_lookup.get("ok"))) and "search_flights" not in called_names:
            origin = ent["origin"]
            destination = ent["destination"]
            if (not origin or not destination) and last_lookup and last_lookup.get("ok"):
                b0 = last_lookup["bookings"][0]
                origin = origin or b0["origin"]
                destination = destination or b0["destination"]
            if origin and destination:
                search_args: dict[str, Any] = {"origin": origin, "destination": destination}
                if ent["date"]:
                    search_args["date"] = ent["date"]
                if ent["fare_class"]:
                    search_args["fare_class"] = ent["fare_class"]
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": self._next_call_id(),
                            "name": "search_flights",
                            "args": search_args,
                        }
                    ],
                }

        # Bước 3A: Thực hiện đổi vé nếu khách muốn đổi và đã có chuyến thay thế phù hợp
        if wants_change and last_lookup and last_lookup.get("ok") and "change_flight" not in called_names:
            b0 = last_lookup["bookings"][0]
            target_flight_id = ent["flight_id"]
            if not target_flight_id and last_search and last_search.get("ok"):
                available = [
                    fl for fl in last_search["flights"]
                    if fl["available"] and fl["flight_id"] != b0["flight_id"]
                ]
                if available:
                    target_flight_id = available[0]["flight_id"]
            if target_flight_id:
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": self._next_call_id(),
                            "name": "change_flight",
                            "args": {
                                "pnr": b0["pnr"],
                                "new_flight_id": target_flight_id,
                            },
                        }
                    ],
                }

        # Bước 3B: Thực hiện đặt vé mới nếu khách muốn đặt và đã cung cấp tên + SĐT
        if wants_book and "book_flight" not in called_names and ent["passenger_name"] and ent["phone"]:
            target_flight_id = ent["flight_id"]
            if not target_flight_id and last_search and last_search.get("ok"):
                available = [fl for fl in last_search["flights"] if fl["available"]]
                if available:
                    target_flight_id = available[0]["flight_id"]
            if target_flight_id:
                book_args: dict[str, Any] = {
                    "flight_id": target_flight_id,
                    "passenger_name": ent["passenger_name"],
                    "phone": ent["phone"],
                }
                if ent["fare_class"]:
                    book_args["fare_class"] = ent["fare_class"]
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": self._next_call_id(),
                            "name": "book_flight",
                            "args": book_args,
                        }
                    ],
                }

        # Bước cuối: Tổng hợp câu trả lời tiếng Việt từ các observation
        parts: list[str] = ["Xin chào quý khách, Vietjet Air Helpdesk xin gửi kết quả xử lý:"]

        if last_change and last_change.get("ok"):
            ub = last_change["updated_booking"]
            prev = last_change["previous_flight"]
            parts.append(
                f"- Đổi vé thành công cho mã đặt chỗ **{ub['pnr']}** ({ub['passenger_name']}): "
                f"từ chuyến **{prev['flight_id']}** ({prev['date']} {prev['departure_time']}) "
                f"sang chuyến **{ub['flight_id']}** ({ub['origin']} -> {ub['destination']}, "
                f"ngày {ub['date']} lúc {ub['departure_time']}, hạng {ub['fare_class']})."
            )
            parts.append(
                f"- Chi phí phát sinh: phí đổi {last_change['change_fee_vnd']:,} VND + "
                f"chênh lệch giá vé {last_change['fare_difference_vnd']:,} VND = "
                f"**{last_change['additional_payment_vnd']:,} VND**."
            )
        elif last_change and not last_change.get("ok"):
            parts.append(f"- Không thể đổi vé: {last_change.get('hint', 'Vui lòng liên hệ tổng đài 1900 1886.')}")

        if last_book and last_book.get("ok"):
            bk = last_book["booking"]
            parts.append(
                f"- Đặt vé thành công! Mã đặt chỗ (PNR): **{bk['pnr']}** | Hành khách: {bk['passenger_name']} "
                f"({bk['phone']})."
            )
            parts.append(
                f"- Hành trình: chuyến **{bk['flight_id']}** ({bk['origin']} -> {bk['destination']}), "
                f"ngày {bk['date']} lúc {bk['departure_time']}, hạng **{bk['fare_class']}** "
                f"(hành lý {bk['baggage_kg']}kg), tổng tiền **{bk['total_vnd']:,} VND**."
            )
        elif last_book and not last_book.get("ok"):
            parts.append(f"- Không thể đặt vé: {last_book.get('hint', 'Chuyến bay không khả dụng.')}")

        if not last_change and not last_book:
            if last_lookup and last_lookup.get("ok"):
                b = last_lookup["bookings"][0]
                parts.append(
                    f"- Mã đặt chỗ **{b['pnr']}** ({b['passenger_name']}): chuyến **{b['flight_id']}** "
                    f"({b['origin']} -> {b['destination']}), ngày {b['date']} lúc {b['departure_time']}, "
                    f"hạng {b['fare_class']}, trạng thái: {b['status_vi']}."
                )
            if last_search and last_search.get("ok"):
                parts.append("- Các chuyến bay phù hợp:")
                for fl in last_search["flights"]:
                    seat_txt = f"còn {fl['seats_available']} chỗ" if fl["available"] else "hết chỗ"
                    parts.append(
                        f"  • **{fl['flight_id']}** | {fl['route']} | {fl['date']} "
                        f"{fl['departure_time']}-{fl['arrival_time']} | {fl['fare_class']} | "
                        f"{fl['price_vnd']:,} VND ({seat_txt})"
                    )
            elif last_search and not last_search.get("ok"):
                parts.append(f"- Tra cứu chuyến bay: {last_search.get('hint', 'Không tìm thấy chuyến bay phù hợp.')}")

        if len(parts) == 1:
            parts.append(
                "Quý khách vui lòng cung cấp thêm mã đặt chỗ (PNR), chặng bay hoặc ngày bay để Vietjet Air hỗ trợ nhanh nhất."
            )

        return {"content": "\n".join(parts), "tool_calls": []}
