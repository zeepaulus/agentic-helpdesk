"""Chạy 3 kịch bản mẫu cho Lab Buổi 1 (Vietjet Air Helpdesk AI Agent) và lưu vào runs/buoi1.txt."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from src.agent import AgentResult, run_helpdesk_agent
from src.llm_client import MockLLMClient, OpenAICompatibleLLMClient
from src.tools import reset_state, set_persist_mode

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    (
        "Case 1 — Tra cứu PNR + Tìm chuyến thay thế + Đổi vé (Multi-step Loop + Pydantic Retry)",
        "Chào Vietjet, kiểm tra giúp mình mã đặt chỗ VJ8A2K (SĐT 0901234567). "
        "Mình muốn đổi vé sang chuyến bay TP.HCM đi Hà Nội ngày 2026-12-19 hạng Eco.",
    ),
    (
        "Case 2 — Tìm chuyến bay + Đặt vé mới (search_flights -> book_flight)",
        "Mình muốn tìm chuyến bay TP.HCM đi Đà Nẵng ngày 2026-12-19 hạng Eco và đặt vé luôn cho "
        "hành khách Phạm Gia Huy, SĐT 0909112233.",
    ),
    (
        "Case 3 — Mã đặt chỗ PNR không tồn tại (Kiểm chứng xử lý lỗi / Bộ phát hiện lặp s1_04)",
        "Kiểm tra giúp mình mã đặt chỗ VJ9999 sao chưa nhận được email vé điện tử? SĐT 0988777666.",
    ),
]


def _format_case(index: int, total: int, title: str, result: AgentResult) -> str:
    classification_json = json.dumps(
        result.intent.model_dump(), ensure_ascii=False, indent=2
    )
    trace_lines = "\n".join(f"  {line}" for line in result.trace)
    return "\n".join(
        [
            "=" * 76,
            f"CASE {index}/{total} ({title})",
            f"Khách hỏi: {result.question}",
            "=" * 76,
            "1) IntentClassification (JSON):",
            classification_json,
            "",
            f"2) Agent Execution Trace (stop_reason={result.stop_reason}, steps_used={result.steps_used}/{result.budget}):",
            trace_lines,
            "",
            "3) Final Answer:",
            result.final_answer,
            "",
        ]
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Chạy Lab Buổi 1 — Vietjet Air Helpdesk AI Agent")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Dùng model thật qua FIT-AI / OpenRouter / OpenAI API đọc từ .env.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Chạy 1 câu hỏi tuỳ chỉnh thay vì 3 kịch bản mẫu.",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Lưu thay đổi đặt vé / đổi vé trực tiếp vào data/bookings.json và data/flights.json.",
    )
    parser.add_argument("--budget", type=int, default=6, help="Ngân sách tối đa số vòng lặp (mặc định: 6).")
    parser.add_argument(
        "--max-repeat",
        type=int,
        default=2,
        help="Dừng khi cùng (tool, args) lặp lại đủ số lần này (mặc định: 2, khớp reference).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/buoi1.txt",
        help="Đường dẫn file lưu output trace (mặc định: runs/buoi1.txt).",
    )
    args = parser.parse_args()

    reset_state()
    set_persist_mode(args.persist)

    llm_client = OpenAICompatibleLLMClient() if args.real else MockLLMClient()
    cases: list[tuple[str, str]] = (
        [("Custom Question", args.question)] if args.question else SAMPLE_QUESTIONS
    )

    sections: list[str] = [
        "Vietjet Air Helpdesk Agent - Lab Buổi 1 Execution Log",
        f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Mode: {llm_client.mode_label}",
        f"Budget: {args.budget} | Max Repeat: {args.max_repeat} | Persist JSON: {args.persist}",
        "",
    ]

    total = len(cases)
    for idx, (title, question) in enumerate(cases, start=1):
        result = run_helpdesk_agent(
            question=question,
            llm_client=llm_client,
            budget=args.budget,
            max_repeat=args.max_repeat,
        )
        sections.append(_format_case(idx, total, title, result))

    output_text = "\n".join(sections)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_text, encoding="utf-8")

    print(output_text)
    print(f"[OK] Đã lưu output vào: {output_path.resolve()}")


if __name__ == "__main__":
    main()
