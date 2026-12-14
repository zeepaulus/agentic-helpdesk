"""Tính năng 2: Bộ Tool nghiệp vụ Vietjet Air trên dữ liệu JSON kèm allowlist & OpenAI schemas."""

from __future__ import annotations

import copy
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FLIGHTS_FILE = DATA_DIR / "flights.json"
BOOKINGS_FILE = DATA_DIR / "bookings.json"

AIRPORT_ALIASES: dict[str, str] = {
    "sgn": "SGN",
    "tp.hcm": "SGN",
    "tp hcm": "SGN",
    "tphcm": "SGN",
    "hcm": "SGN",
    "ho chi minh": "SGN",
    "tp ho chi minh": "SGN",
    "sai gon": "SGN",
    "tan son nhat": "SGN",
    "han": "HAN",
    "ha noi": "HAN",
    "hanoi": "HAN",
    "noi bai": "HAN",
    "dad": "DAD",
    "da nang": "DAD",
    "danang": "DAD",
}

CHANGE_FEE_BY_CLASS: dict[str, int] = {
    "eco": 350000,
    "deluxe": 0,
    "skyboss": 0,
}

_PERSIST_CHANGES = False
_FLIGHTS_CACHE: list[dict[str, Any]] | None = None
_BOOKINGS_CACHE: list[dict[str, Any]] | None = None
_PNR_SEQ = 100


def set_persist_mode(persist: bool) -> None:
    """Bật/tắt chế độ lưu thay đổi đặt vé & đổi vé xuống data/*.json."""
    global _PERSIST_CHANGES
    _PERSIST_CHANGES = persist


def reset_state() -> None:
    """Tải lại dữ liệu gốc từ data/flights.json và data/bookings.json."""
    global _FLIGHTS_CACHE, _BOOKINGS_CACHE, _PNR_SEQ
    _FLIGHTS_CACHE = None
    _BOOKINGS_CACHE = None
    _PNR_SEQ = 100


def _normalize_text(value: str) -> str:
    """Chuẩn hoá chữ thường, bỏ dấu tiếng Việt để so khớp linh hoạt."""
    nfkd = unicodedata.normalize("NFKD", value.lower().strip())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d")


def _normalize_phone(phone: str) -> str:
    return re.sub(r"\D+", "", phone)


def _normalize_airport(value: str | None) -> str | None:
    if not value or not value.strip():
        return None
    norm = _normalize_text(value)
    if norm in AIRPORT_ALIASES:
        return AIRPORT_ALIASES[norm]
    for alias, code in AIRPORT_ALIASES.items():
        if alias in norm:
            return code
    return value.strip().upper()


def _get_flights() -> list[dict[str, Any]]:
    global _FLIGHTS_CACHE
    if _FLIGHTS_CACHE is None:
        _FLIGHTS_CACHE = json.loads(FLIGHTS_FILE.read_text(encoding="utf-8"))
    return _FLIGHTS_CACHE


def _get_bookings() -> list[dict[str, Any]]:
    global _BOOKINGS_CACHE
    if _BOOKINGS_CACHE is None:
        _BOOKINGS_CACHE = json.loads(BOOKINGS_FILE.read_text(encoding="utf-8"))
    return _BOOKINGS_CACHE


def _persist_if_enabled() -> None:
    if not _PERSIST_CHANGES:
        return
    if _FLIGHTS_CACHE is not None:
        FLIGHTS_FILE.write_text(
            json.dumps(_FLIGHTS_CACHE, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if _BOOKINGS_CACHE is not None:
        BOOKINGS_FILE.write_text(
            json.dumps(_BOOKINGS_CACHE, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _generate_pnr(existing_pnrs: set[str]) -> str:
    global _PNR_SEQ
    while True:
        _PNR_SEQ += 1
        candidate = f"VJ{_PNR_SEQ:03d}X"
        if candidate not in existing_pnrs:
            return candidate


def search_flights(
    origin: str,
    destination: str,
    date: str | None = None,
    fare_class: str | None = None,
) -> dict[str, Any]:
    """Tìm chuyến bay Vietjet Air theo chặng bay (origin -> destination), ngày bay và hạng vé."""
    origin_code = _normalize_airport(origin)
    dest_code = _normalize_airport(destination)
    if not origin_code or not dest_code:
        return {
            "ok": False,
            "error": "Thiếu điểm đi hoặc điểm đến.",
            "hint": "Cần cung cấp origin và destination (ví dụ: SGN -> HAN hoặc TP.HCM -> Đà Nẵng).",
        }

    try:
        flights_data = _get_flights()
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"Không thể đọc dữ liệu chuyến bay: {exc}",
            "hint": "Kiểm tra lại file data/flights.json hoặc báo bộ phận kỹ thuật.",
        }

    clean_date = date.strip() if date and date.strip() else None
    norm_class = _normalize_text(fare_class) if fare_class and fare_class.strip() else None

    matches: list[dict[str, Any]] = []
    for fl in flights_data:
        if fl["origin"].upper() != origin_code or fl["destination"].upper() != dest_code:
            continue
        if clean_date and fl["date"] != clean_date:
            continue
        if norm_class and _normalize_text(fl["fare_class"]) != norm_class:
            continue
        matches.append(
            {
                "flight_id": fl["flight_id"],
                "route": f"{fl['origin']} ({fl['origin_city']}) -> {fl['destination']} ({fl['destination_city']})",
                "date": fl["date"],
                "departure_time": fl["departure_time"],
                "arrival_time": fl["arrival_time"],
                "fare_class": fl["fare_class"],
                "price_vnd": fl["price_vnd"],
                "seats_available": fl["seats_available"],
                "available": fl["seats_available"] > 0,
            }
        )

    if not matches:
        return {
            "ok": False,
            "query": {
                "origin": origin_code,
                "destination": dest_code,
                "date": clean_date,
                "fare_class": fare_class,
            },
            "error": f"Không tìm thấy chuyến bay chặng {origin_code} -> {dest_code} khớp bộ lọc.",
            "hint": "Thử bỏ bộ lọc fare_class hoặc date để xem tất cả chuyến bay hiện có trên chặng này.",
        }

    return {"ok": True, "count": len(matches), "flights": matches}


def book_flight(
    flight_id: str,
    passenger_name: str,
    phone: str,
    fare_class: str | None = None,
) -> dict[str, Any]:
    """Đặt vé máy bay mới cho hành khách trên chuyến bay còn chỗ và cấp mã đặt chỗ PNR."""
    if not flight_id or not passenger_name or not phone:
        return {
            "ok": False,
            "error": "Thiếu thông tin bắt buộc để đặt vé.",
            "hint": "Cần cung cấp đủ flight_id (vd: VJ624), passenger_name (họ tên) và phone (SĐT).",
        }

    flights = _get_flights()
    target_flight = next(
        (fl for fl in flights if fl["flight_id"].upper() == flight_id.strip().upper()),
        None,
    )
    if target_flight is None:
        return {
            "ok": False,
            "error": f"Không tìm thấy chuyến bay '{flight_id}'.",
            "hint": "Hãy gọi search_flights trước để lấy đúng mã flight_id hợp lệ.",
        }

    if target_flight["seats_available"] <= 0:
        return {
            "ok": False,
            "error": f"Chuyến bay {target_flight['flight_id']} đã hết chỗ.",
            "hint": "Vui lòng chọn một chuyến bay khác còn ghế trống (available=true).",
        }

    bookings = _get_bookings()
    new_pnr = _generate_pnr({b["pnr"].upper() for b in bookings})
    selected_class = (
        fare_class.strip() if fare_class and fare_class.strip() else target_flight["fare_class"]
    )
    baggage_kg = 20 if _normalize_text(selected_class) in ("deluxe", "skyboss") else 7

    new_booking = {
        "pnr": new_pnr,
        "passenger_name": passenger_name.strip(),
        "phone": _normalize_phone(phone),
        "flight_id": target_flight["flight_id"],
        "origin": target_flight["origin"],
        "destination": target_flight["destination"],
        "date": target_flight["date"],
        "departure_time": target_flight["departure_time"],
        "fare_class": selected_class,
        "status": "confirmed",
        "status_vi": "Đã đặt chỗ và xác nhận thành công",
        "baggage_kg": baggage_kg,
        "total_vnd": target_flight["price_vnd"],
    }
    target_flight["seats_available"] -= 1
    bookings.append(new_booking)
    _persist_if_enabled()

    return {
        "ok": True,
        "booking": copy.deepcopy(new_booking),
        "seats_remaining": target_flight["seats_available"],
    }


def lookup_booking(pnr: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Tra cứu thông tin đặt chỗ Vietjet Air từ data/bookings.json theo mã PNR hoặc SĐT."""
    clean_pnr = pnr.strip().upper() if pnr and pnr.strip() else None
    clean_phone = _normalize_phone(phone) if phone and phone.strip() else None

    if not clean_pnr and not clean_phone:
        return {
            "ok": False,
            "error": "Thiếu thông tin định danh đặt chỗ.",
            "hint": "Cần cung cấp ít nhất mã đặt chỗ pnr (ví dụ: VJ8A2K) hoặc số điện thoại phone (ví dụ: 0901234567).",
        }

    try:
        bookings = _get_bookings()
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "error": f"Không thể đọc dữ liệu đặt chỗ: {exc}",
            "hint": "Kiểm tra lại file data/bookings.json hoặc báo bộ phận kỹ thuật.",
        }

    matches: list[dict[str, Any]] = []
    for b in bookings:
        pnr_ok = clean_pnr is not None and b["pnr"].upper() == clean_pnr
        phone_ok = clean_phone is not None and _normalize_phone(b["phone"]) == clean_phone
        if pnr_ok or phone_ok:
            matches.append(copy.deepcopy(b))

    if not matches:
        return {
            "ok": False,
            "query": {"pnr": clean_pnr, "phone": clean_phone},
            "error": f"Không tìm thấy đặt chỗ khớp PNR '{clean_pnr or ''}' / SĐT '{clean_phone or ''}'.",
            "hint": (
                "Mã đặt chỗ không tồn tại trong hệ thống. Không gọi lặp lại cùng tham số; "
                "hãy báo khách kiểm tra lại mã PNR (6 ký tự, vd: VJ8A2K) hoặc đề nghị chuyển tổng đài viên 1900 1886."
            ),
        }

    return {"ok": True, "count": len(matches), "bookings": matches}


def change_flight(pnr: str, new_flight_id: str) -> dict[str, Any]:
    """Đổi chuyến bay cho một mã đặt chỗ PNR sang số hiệu chuyến bay mới còn chỗ."""
    if not pnr or not new_flight_id:
        return {
            "ok": False,
            "error": "Thiếu mã đặt chỗ PNR hoặc mã chuyến bay mới.",
            "hint": "Cần cung cấp đủ pnr (vd: VJ8A2K) và new_flight_id (vd: VJ152).",
        }

    bookings = _get_bookings()
    booking = next((b for b in bookings if b["pnr"].upper() == pnr.strip().upper()), None)
    if booking is None:
        return {
            "ok": False,
            "error": f"Không tìm thấy mã đặt chỗ '{pnr}'.",
            "hint": "Kiểm tra lại mã đặt chỗ bằng lookup_booking hoặc chuyển nhân viên hỗ trợ.",
        }

    if booking["status"] == "checked_in":
        return {
            "ok": False,
            "error": f"Mã đặt chỗ {booking['pnr']} đã làm thủ tục check-in nên không thể tự đổi online.",
            "hint": "Báo khách cần chuyển tổng đài viên Vietjet Air (1900 1886) hỗ trợ hủy check-in trước khi đổi chuyến.",
        }

    flights = _get_flights()
    new_flight = next(
        (fl for fl in flights if fl["flight_id"].upper() == new_flight_id.strip().upper()),
        None,
    )
    if new_flight is None:
        return {
            "ok": False,
            "error": f"Không tìm thấy chuyến bay mới '{new_flight_id}'.",
            "hint": "Hãy gọi search_flights để tìm mã chuyến bay hợp lệ trước khi gọi change_flight.",
        }

    if booking["flight_id"].upper() == new_flight["flight_id"].upper():
        return {
            "ok": False,
            "error": f"Vé {booking['pnr']} hiện đã nằm trên chuyến {new_flight['flight_id']}.",
            "hint": "Chọn một chuyến bay khác với chuyến hiện tại của khách.",
        }

    if new_flight["seats_available"] <= 0:
        return {
            "ok": False,
            "error": f"Chuyến bay {new_flight['flight_id']} đã hết chỗ trống.",
            "hint": "Gọi search_flights để chọn chuyến bay khác còn ghế (available=true).",
        }

    old_flight_id = booking["flight_id"]
    old_date = booking["date"]
    old_time = booking["departure_time"]
    old_price = booking["total_vnd"]

    old_flight = next((fl for fl in flights if fl["flight_id"].upper() == old_flight_id.upper()), None)
    if old_flight is not None:
        old_flight["seats_available"] += 1
    new_flight["seats_available"] -= 1

    change_fee = CHANGE_FEE_BY_CLASS.get(_normalize_text(booking["fare_class"]), 350000)
    fare_diff = max(0, new_flight["price_vnd"] - old_price)
    additional_payment = change_fee + fare_diff

    booking["flight_id"] = new_flight["flight_id"]
    booking["origin"] = new_flight["origin"]
    booking["destination"] = new_flight["destination"]
    booking["date"] = new_flight["date"]
    booking["departure_time"] = new_flight["departure_time"]
    booking["total_vnd"] = new_flight["price_vnd"]
    booking["status"] = "changed"
    booking["status_vi"] = f"Đã đổi chuyến thành công từ {old_flight_id} sang {new_flight['flight_id']}"
    _persist_if_enabled()

    return {
        "ok": True,
        "pnr": booking["pnr"],
        "previous_flight": {
            "flight_id": old_flight_id,
            "date": old_date,
            "departure_time": old_time,
        },
        "updated_booking": copy.deepcopy(booking),
        "change_fee_vnd": change_fee,
        "fare_difference_vnd": fare_diff,
        "additional_payment_vnd": additional_payment,
    }


# Danh sách Tool cho phép thực thi (Harness Allowlist - tương thích cả TOOLS và TOOL_REGISTRY)
TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "search_flights": search_flights,
    "book_flight": book_flight,
    "lookup_booking": lookup_booking,
    "change_flight": change_flight,
}
TOOL_REGISTRY = TOOLS

# OpenAI-compatible Tool Schemas (dùng kiểu "string" chuẩn cho tham số tuỳ chọn để tương thích vLLM/Qwen-27B)
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": (
                "Tìm kiếm chuyến bay Vietjet Air, giờ khởi hành, giá vé và số ghế trống "
                "theo điểm đi, điểm đến, ngày bay và hạng vé."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {
                        "type": "string",
                        "description": "Mã sân bay hoặc tên thành phố khởi hành (vd: 'SGN', 'TP.HCM', 'HAN', 'Hà Nội').",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Mã sân bay hoặc tên thành phố điểm đến (vd: 'HAN', 'Hà Nội', 'DAD', 'Đà Nẵng').",
                    },
                    "date": {
                        "type": "string",
                        "description": "Ngày bay định dạng YYYY-MM-DD (tuỳ chọn, vd: '2026-12-19').",
                    },
                    "fare_class": {
                        "type": "string",
                        "description": "Hạng vé cần lọc (tuỳ chọn): 'Eco', 'Deluxe', hoặc 'SkyBoss'.",
                    },
                },
                "required": ["origin", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_flight",
            "description": (
                "Đặt vé máy bay Vietjet Air mới cho hành khách trên một chuyến bay còn chỗ và cấp mã đặt chỗ PNR."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "flight_id": {
                        "type": "string",
                        "description": "Số hiệu chuyến bay cần đặt (vd: 'VJ624', 'VJ152').",
                    },
                    "passenger_name": {
                        "type": "string",
                        "description": "Họ và tên đầy đủ của hành khách (vd: 'Phạm Gia Huy').",
                    },
                    "phone": {
                        "type": "string",
                        "description": "Số điện thoại liên hệ của hành khách (vd: '0909112233').",
                    },
                    "fare_class": {
                        "type": "string",
                        "description": "Hạng vé mong muốn (tuỳ chọn): 'Eco', 'Deluxe', hoặc 'SkyBoss'.",
                    },
                },
                "required": ["flight_id", "passenger_name", "phone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_booking",
            "description": (
                "Tra cứu thông tin đơn đặt vé Vietjet Air theo mã đặt chỗ PNR (6 ký tự, vd: VJ8A2K) "
                "hoặc số điện thoại khách hàng."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pnr": {
                        "type": "string",
                        "description": "Mã đặt chỗ PNR gồm 6 ký tự (vd: 'VJ8A2K').",
                    },
                    "phone": {
                        "type": "string",
                        "description": "Số điện thoại hành khách (vd: '0901234567').",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "change_flight",
            "description": (
                "Thực hiện đổi chuyến bay cho mã đặt chỗ PNR hiện có sang số hiệu chuyến bay mới còn chỗ, "
                "tự động tính phí đổi và chênh lệch giá vé."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pnr": {
                        "type": "string",
                        "description": "Mã đặt chỗ PNR cần đổi vé (vd: 'VJ8A2K').",
                    },
                    "new_flight_id": {
                        "type": "string",
                        "description": "Số hiệu chuyến bay mới muốn chuyển sang (vd: 'VJ152').",
                    },
                },
                "required": ["pnr", "new_flight_id"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Harness kiểm tra allowlist và thực thi Tool an toàn."""
    if name not in TOOLS:
        return {
            "ok": False,
            "error": f"Tool '{name}' không được phép (không nằm trong allowlist).",
            "hint": f"Chỉ được gọi các tool hợp lệ: {', '.join(sorted(TOOLS))}.",
        }
    try:
        return TOOLS[name](**arguments)
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "error": f"Tham số truyền vào '{name}' không đúng schema: {exc}",
            "hint": "Kiểm tra lại tên và kiểu dữ liệu tham số theo schema của tool.",
        }
