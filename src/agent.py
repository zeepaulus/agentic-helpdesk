"""Vòng lặp Agent có allowlist, ngân sách bước (s1_03) và bộ phát hiện lặp (s1_04) cho Vietjet Air."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from src.schemas import IntentClassification, classify_intent
from src.tools import TOOL_SCHEMAS, execute_tool

SYSTEM_PROMPT = (
    "Bạn là trợ lý chăm sóc khách hàng (Helpdesk Agent) của hãng hàng không Vietjet Air.\n"
    "Quy tắc bắt buộc:\n"
    "1. Luôn dùng các tool được cung cấp (search_flights, book_flight, lookup_booking, change_flight) "
    "để tra cứu hoặc thao tác trên dữ liệu; tuyệt đối không tự bịa mã PNR, số hiệu chuyến bay hay giá vé.\n"
    "2. Khi khách đã cung cấp đủ thông tin để đặt vé (chặng/ngày + họ tên + SĐT) hoặc đổi vé (mã PNR + chặng/ngày/hạng vé mới), "
    "hãy chủ động gọi search_flights để tìm chuyến phù hợp rồi gọi luôn book_flight hoặc change_flight để hoàn tất yêu cầu.\n"
    "3. Nếu tool trả về ok=false (không tìm thấy hoặc không đủ điều kiện), không gọi lặp lại cùng tham số; "
    "hãy thông báo rõ lý do cho khách và đề nghị chuyển tổng đài viên Vietjet Air (1900 1886).\n"
    "4. Trả lời ngắn gọn, lịch sự bằng tiếng Việt dựa trên kết quả tool, không dùng emoji."
)


class LoopDetector:
    """Bộ phát hiện lặp dựa trên tín hiệu s1_04: trùng (tool, canonical_args) hoặc trùng observation liên tiếp."""

    def __init__(self, max_repeat: int = 2) -> None:
        self.max_repeat = max_repeat
        self._action_counts: Counter[tuple[str, str]] = Counter()
        self._recent_observations: list[str] = []

    @staticmethod
    def canonical_args(args: dict[str, Any]) -> str:
        return json.dumps(args, sort_keys=True, ensure_ascii=False)

    def check_action(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str | None]:
        args_json = self.canonical_args(args)
        key = (tool_name, args_json)
        self._action_counts[key] += 1
        count = self._action_counts[key]
        if count >= self.max_repeat:
            return (
                True,
                f"Phát hiện lặp tool {tool_name}({args_json}) lần thứ {count} "
                f"(ngưỡng max_repeat={self.max_repeat}).",
            )
        return False, None

    def check_observation(self, observation: dict[str, Any]) -> tuple[bool, str | None]:
        # Ngưỡng lặp observation dùng tối thiểu 3 để cho phép thử lại bằng tham số khác (vd: tra PNR rồi tra SĐT)
        obs_threshold = max(3, self.max_repeat + 1)
        sig = json.dumps(observation, sort_keys=True, ensure_ascii=False)
        self._recent_observations.append(sig)
        if len(self._recent_observations) >= obs_threshold:
            tail = self._recent_observations[-obs_threshold:]
            if all(item == tail[0] for item in tail):
                return (
                    True,
                    f"Phát hiện lặp observation: cùng một kết quả lặp lại {obs_threshold} lần liên tiếp.",
                )
        return False, None


@dataclass
class AgentResult:
    question: str
    intent: IntentClassification
    final_answer: str
    stop_reason: str  # completed | loop_detected | budget_exceeded
    steps_used: int
    budget: int
    trace: list[str] = field(default_factory=list)


def assistant_msg(reply: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hoá assistant message đúng đặc tả OpenAI Chat Completions (tương thích vLLM/FIT-AI)."""
    msg: dict[str, Any] = {"role": "assistant", "content": reply.get("content")}
    tool_calls = reply.get("tool_calls") or []
    if tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ]
    return msg


def tool_msg(call_id: str, observation: dict[str, Any]) -> dict[str, Any]:
    """Đóng gói kết quả tool thành ToolMessage chuẩn OpenAI API."""
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(observation, ensure_ascii=False),
    }


def run_helpdesk_agent(
    question: str,
    llm_client: Any,
    budget: int = 6,
    max_repeat: int = 2,
) -> AgentResult:
    """Chạy đầy đủ pipeline: Phân loại ý định (Pydantic) -> Vòng lặp Agent có budget & loop detector."""
    if budget < 1:
        raise ValueError("budget must be at least 1")
    if max_repeat < 2:
        raise ValueError("max_repeat must be at least 2")

    trace: list[str] = []

    # Chặng 0: Phân loại ý định ra JSON có schema Pydantic + retry (Tính năng 1)
    intent_result, intent_trace = classify_intent(question, llm_client, max_retries=2)
    trace.extend(intent_trace)

    # Chặng 1: Dựng ngữ cảnh ban đầu cho vòng lặp Agent
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    detector = LoopDetector(max_repeat=max_repeat)

    # Chặng 2..5: Vòng lặp Agent với điều kiện dừng ngân sách bước (s1_03) và phát hiện lặp (s1_04)
    for step in range(1, budget + 1):
        reply = llm_client.chat(messages, TOOL_SCHEMAS)
        messages.append(assistant_msg(reply))

        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            final_text = (reply.get("content") or "").strip()
            trace.append(f"[Step {step}/{budget}] STOP (completed): Agent hoàn tất và trả lời khách hàng.")
            return AgentResult(
                question=question,
                intent=intent_result,
                final_answer=final_text,
                stop_reason="completed",
                steps_used=step,
                budget=budget,
                trace=trace,
            )

        for call in tool_calls:
            tool_name = str(call.get("name") or "")
            tool_args = call.get("args") or {}
            args_json = detector.canonical_args(tool_args)

            # Kiểm tra lặp hành động trước khi thực thi tool (s1_04)
            is_action_loop, loop_msg = detector.check_action(tool_name, tool_args)
            if is_action_loop:
                trace.append(f"[Step {step}/{budget}] STOP (loop_detected): {loop_msg}")
                handoff_answer = (
                    "Hệ thống phát hiện thao tác tra cứu bị lặp lại mà chưa có thông tin mới. "
                    "Yêu cầu của quý khách đã được chuyển sang tổng đài viên Vietjet Air (1900 1886) để kiểm tra trực tiếp."
                )
                return AgentResult(
                    question=question,
                    intent=intent_result,
                    final_answer=handoff_answer,
                    stop_reason="loop_detected",
                    steps_used=step,
                    budget=budget,
                    trace=trace,
                )

            # Harness kiểm tra allowlist và thực thi Tool
            observation = execute_tool(tool_name, tool_args)
            trace.append(
                f"[Step {step}/{budget}] CALL {tool_name}({args_json}) -> "
                f"{json.dumps(observation, ensure_ascii=False)}"
            )
            messages.append(tool_msg(call["id"], observation))

            # Kiểm tra lặp observation liên tiếp
            is_obs_loop, obs_loop_msg = detector.check_observation(observation)
            if is_obs_loop:
                trace.append(f"[Step {step}/{budget}] STOP (loop_detected): {obs_loop_msg}")
                handoff_answer = (
                    "Hệ thống nhận thấy kết quả tra cứu không có tiến triển mới sau nhiều lần thử. "
                    "Yêu cầu của quý khách đã được chuyển sang tổng đài viên Vietjet Air (1900 1886) hỗ trợ."
                )
                return AgentResult(
                    question=question,
                    intent=intent_result,
                    final_answer=handoff_answer,
                    stop_reason="loop_detected",
                    steps_used=step,
                    budget=budget,
                    trace=trace,
                )

    # Chạm trần ngân sách bước (Kiểu dừng 2 - Slide 70)
    trace.append(f"[Step {budget}/{budget}] STOP (budget_exceeded): Đã hết ngân sách {budget} bước.")
    return AgentResult(
        question=question,
        intent=intent_result,
        final_answer=(
            f"Yêu cầu chưa thể hoàn tất trong giới hạn {budget} bước xử lý (budget_exceeded). "
            "Quý khách vui lòng thử lại hoặc liên hệ tổng đài viên Vietjet Air (1900 1886)."
        ),
        stop_reason="budget_exceeded",
        steps_used=budget,
        budget=budget,
        trace=trace,
    )
