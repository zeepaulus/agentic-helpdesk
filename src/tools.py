"""Tính năng 2: Hai Tool đọc trên dữ liệu giả JSON (tra đơn hàng, tra tồn kho)."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ORDERS_FILE = DATA_DIR / "orders.json"
INVENTORY_FILE = DATA_DIR / "inventory.json"


def _normalize_text(value: str) -> str:
    """Chuẩn hoá chữ thường, bỏ dấu tiếng Việt để so khớp linh hoạt."""
    nfkd = unicodedata.normalize("NFKD", value.lower().strip())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).replace("đ", "d")


def _normalize_phone(phone: str) -> str:
    return re.sub(r"\D+", "", phone)


def _load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def lookup_order(order_id: str | None = None, phone: str | None = None) -> dict[str, Any]:
    """Tra cứu thông tin đơn hàng từ data/orders.json theo mã đơn (order_id) hoặc SĐT (phone)."""
    if not order_id and not phone:
        return {
            "found": False,
            "error": "missing_identifier",
            "hint": "Cần cung cấp ít nhất order_id (ví dụ NG-1001) hoặc phone (ví dụ 0901234567).",
        }

    orders = _load_json(ORDERS_FILE)
    matches: list[dict[str, Any]] = []

    target_id = order_id.strip().upper() if order_id else None
    target_phone = _normalize_phone(phone) if phone else None

    for order in orders:
        id_ok = target_id is not None and order["order_id"].upper() == target_id
        phone_ok = target_phone is not None and _normalize_phone(order["phone"]) == target_phone
        if target_id and target_phone:
            if id_ok or phone_ok:
                matches.append(order)
        elif id_ok or phone_ok:
            matches.append(order)

    if not matches:
        return {
            "found": False,
            "query": {"order_id": order_id, "phone": phone},
            "error": "order_not_found",
            "hint": (
                "Không tìm thấy đơn hàng khớp mã đơn hoặc SĐT trong hệ thống. "
                "Không cần gọi lại cùng tham số; hãy báo khách kiểm tra lại mã đơn hoặc chuyển nhân viên hỗ trợ."
            ),
        }

    compact_orders = [
        {
            "order_id": o["order_id"],
            "customer_name": o["customer_name"],
            "phone": o["phone"],
            "status": o["status"],
            "status_vi": o["status_vi"],
            "carrier": o["carrier"],
            "tracking_code": o["tracking_code"],
            "estimated_delivery": o["estimated_delivery"],
            "total_vnd": o["total_vnd"],
            "items": [
                {
                    "sku": it["sku"],
                    "product_name": it["product_name"],
                    "size": it["size"],
                    "color": it["color"],
                    "quantity": it["quantity"],
                }
                for it in o["items"]
            ],
        }
        for o in matches
    ]
    return {"found": True, "count": len(compact_orders), "orders": compact_orders}


def check_inventory(
    product_name: str,
    size: str | None = None,
    color: str | None = None,
) -> dict[str, Any]:
    """Tra cứu tồn kho sản phẩm từ data/inventory.json theo tên sản phẩm, size và màu sắc."""
    if not product_name or not product_name.strip():
        return {
            "found": False,
            "error": "missing_product_name",
            "hint": "Cần cung cấp tên sản phẩm (ví dụ: 'Alpine Pro', 'TrekLite 35L', 'Summit 2P').",
        }

    inventory = _load_json(INVENTORY_FILE)
    norm_query = _normalize_text(product_name)
    query_tokens = [tok for tok in re.split(r"\s+", norm_query) if tok]
    norm_size = _normalize_text(size) if size else None
    norm_color = _normalize_text(color) if color else None

    matches: list[dict[str, Any]] = []
    for item in inventory:
        haystack = _normalize_text(f"{item['product_name']} {item['category']} {item['sku']}")
        name_ok = norm_query in haystack or all(tok in haystack for tok in query_tokens)
        if not name_ok:
            continue
        if norm_size and _normalize_text(item["size"]) != norm_size:
            continue
        if norm_color and norm_color not in _normalize_text(item["color"]):
            continue
        matches.append(
            {
                "sku": item["sku"],
                "product_name": item["product_name"],
                "size": item["size"],
                "color": item["color"],
                "in_stock": item["stock"] > 0,
                "stock": item["stock"],
                "price_vnd": item["price_vnd"],
                "warehouse": item["warehouse"],
            }
        )

    if not matches:
        return {
            "found": False,
            "query": {"product_name": product_name, "size": size, "color": color},
            "error": "product_not_found",
            "hint": "Không tìm thấy biến thể khớp. Có thể bỏ bớt bộ lọc size/color để kiểm tra các biến thể còn lại.",
        }

    return {"found": True, "count": len(matches), "items": matches}


# Danh sách Tool cho phép thực thi (Harness Allowlist)
TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order": lookup_order,
    "check_inventory": check_inventory,
}

# OpenAI-compatible Tool Schemas gửi cho model
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Tra cứu trạng thái đơn hàng, mã vận đơn và ngày giao dự kiến của NovaGear Outdoor "
                "dựa trên mã đơn hàng (order_id) hoặc số điện thoại (phone)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": ["string", "null"],
                        "description": "Mã đơn hàng, ví dụ: NG-1001",
                    },
                    "phone": {
                        "type": ["string", "null"],
                        "description": "Số điện thoại khách hàng, ví dụ: 0901234567",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": (
                "Kiểm tra số lượng tồn kho, giá bán và kho hàng của sản phẩm NovaGear Outdoor "
                "theo tên sản phẩm, size và màu sắc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "Tên hoặc từ khoá sản phẩm, ví dụ: 'Áo khoác Alpine Pro', 'Balo TrekLite 35L'",
                    },
                    "size": {
                        "type": ["string", "null"],
                        "description": "Kích cỡ cần kiểm tra (nếu có), ví dụ: 'M', 'L', '35L'",
                    },
                    "color": {
                        "type": ["string", "null"],
                        "description": "Màu sắc cần kiểm tra (nếu có), ví dụ: 'Xanh rêu', 'Đen'",
                    },
                },
                "required": ["product_name"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Harness kiểm tra allowlist và thực thi Tool an toàn."""
    if name not in TOOL_REGISTRY:
        return {
            "found": False,
            "error": "unknown_tool",
            "hint": f"Tool '{name}' không tồn tại trong danh sách cho phép: {list(TOOL_REGISTRY.keys())}",
        }
    try:
        return TOOL_REGISTRY[name](**arguments)
    except TypeError as exc:
        return {
            "found": False,
            "error": "invalid_arguments",
            "hint": f"Tham số truyền vào '{name}' không đúng schema: {exc}",
        }
