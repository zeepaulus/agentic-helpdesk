"""Chạy 3 câu hỏi mẫu cho Lab Buổi 1 (NovaGear Outdoor Helpdesk Agent) và lưu vào runs/buoi1.txt."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from src.agent import run_helpdesk_agent
from src.llm_client import MockLLMClient, OpenAICompatibleLLMClient

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    (
        "Case 1 — Tra đơn hàng + Tra tồn kho (Multi-step Agent Loop + Pydantic Retry)",
        "Chào shop, kiểm tra giúp mình đơn hàng NG-1001 (SĐT 0901234567) đang ở đâu rồi? "
        "Mình cũng muốn xem áo khoác Alpine Pro size L màu Xanh rêu còn hàng không để tính đổi size.",
    ),
    (
        "Case 2 — Tra tồn kho sản phẩm",
        "Shop ơi balo TrekLite 35L màu Đen hiện còn hàng không, giá bao nhiêu?",
    ),
    (
        "Case 3 — Không tìm thấy đơn hàng (Kích hoạt Bộ phát hiện lặp s1_04 & chuyển nhân viên)",
        "Đơn hàng NG-9999 của mình sao mãi chưa thấy giao vậy? SĐT mình là 0988777666.",
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Lab Buổi 1 — NovaGear Outdoor Helpdesk Agent")
    parser.add_argument(
        "--real",
        action="store_true",
        help="Dùng model thật qua OpenAI-compatible API (đọc LLM_BASE_URL, LLM_API_KEY, LLM_MODEL từ .env).",
    )
    parser.add_argument("--budget", type=int, default=6, help="Ngân sách tối đa số vòng lặp (mặc định: 6).")
    parser.add_argument(
        "--max-repeat",
        type=int,
        default=3,
        help="Ngưỡng phát hiện lặp (tool, args) hoặc observation (mặc định: 3).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="runs/buoi1.txt",
        help="Đường dẫn file lưu output (mặc định: runs/buoi1.txt).",
    )
    args = parser.parse_args()

    llm_client = OpenAICompatibleLLMClient() if args.real else MockLLMClient()

    lines: list[str] = [
        "=" * 80,
        "NOVAGEAR OUTDOOR — HELPDESK AI AGENT (LAB BUỔI 1)",
        f"Thời gian chạy : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Chế độ model   : {llm_client.mode_label}",
        f"Cấu hình       : budget={args.budget}, max_repeat={args.max_repeat}",
        "=" * 80,
        "",
    ]

    for idx, (title, question) in enumerate(SAMPLE_QUESTIONS, start=1):
        result = run_helpdesk_agent(
            question=question,
            llm_client=llm_client,
            budget=args.budget,
            max_repeat=args.max_repeat,
        )
        lines.extend(
            [
                f"--- [{idx}/3] {title} ---",
                f"Khách hỏi : {result.question}",
                f"Intent    : {result.intent.model_dump_json(ensure_ascii=False)}",
                f"Trạng thái: stop_reason={result.stop_reason} | steps_used={result.steps_used}/{result.budget}",
                "Trace:",
                *[f"  {t}" for t in result.trace],
                "Trả lời cuối:",
                result.final_answer,
                "",
            ]
        )

    output_text = "\n".join(lines)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_text, encoding="utf-8")

    print(output_text)
    print(f"[OK] Đã lưu output vào: {output_path.resolve()}")


if __name__ == "__main__":
    main()
