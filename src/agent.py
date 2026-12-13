"""Vòng lặp Agent có ngân sách bước (s1_03) và bộ phát hiện lặp (s1_04)."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from src.schemas import IntentClassification, classify_intent
from src.tools import TOOL_SCHEMAS, execute_tool

SYSTEM_PROMPT = """Bạn là trợ lý Helpdesk AI của cửa hàng đồ dã ngoại NovaGear Outdoor.
Nguyên tắc hoạt động:
1. Chỉ dùng dữ liệu thật từ kết quả Tool (lookup_order, check_inventory); tuyệt đối không bịa mã đơn hay số lượng tồn kho.
2. Nếu Tool trả về không tìm thấy dữ liệu (found=false), không lặp lại cùng lời gọi với tham số y hệt; hãy báo rõ cho khách hoặc đề nghị chuyển nhân viên hỗ trợ.
3. Trả lời bằng tiếng Việt, ngắn gọn, lịch sự và đầy đủ thông tin.
"""


class LoopDetector:
    """Bộ phát hiện lặp dựa trên 2 tín hiệu của s1_04: trùng (tool, args) và trùng observation."""

    def __init__(self, max_same_action: int = 3, max_same_observation: int = 3) -> None:
        self.max_same_action = max_same_action
        self.max_same_observation = max_same_observation
        self._action_counts: Counter[tuple[str, str]] = Counter()
        self._recent_observations: list[str] = []

    @staticmethod
    def _canonical_args(args: dict[str, Any]) -> str:
        return json.dumps(args, sort_keys=True, ensure_ascii=False)

    def check_action(self, tool_name: str, args: dict[str, Any]) -> tuple[bool, str | None]:
        key = (tool_name, self._canonical_args(args))
        self._action_counts[key] += 1
        count = self._action_counts[key]
        if count >= self.max_same_action:
            return (
                True,
                f"Phát hiện lặp hành động: {tool_name}({key[1]}) đã bị gọi {count} lần "
                f"(ngưỡng dừng: {self.max_same_action}).",
            )
        return False, None

    def check_observation(self, observation: dict[str, Any]) -> tuple[bool, str | None]:
        sig = json.dumps(observation, sort_keys=True, ensure_ascii=False)
        self._recent_observations.append(sig)
        if len(self._recent_observations) >= self.max_same_observation:
            tail = self._recent_observations[-self.max_same_observation :]
            if all(item == tail[0] for item in tail):
                return (
                    True,
                    f"Phát hiện lặp observation: cùng một kết quả lặp lại {self.max_same_observation} lần liên tiếp.",
                )
        return False, None


@dataclass
class AgentResult:
    question: str
    intent: IntentClassification
    final_answer: str
    stop_reason: str  # completed | loop_detected | budget_exhausted
    steps_used: int
    budget: int
    trace: list[str] = field(default_factory=list)


def _format_assistant_message(reply: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hoá assistant message cho cả OpenAI API và Mock client."""
    msg: dict[str, Any] = {"role": "assistant", "content": reply.get("content") or ""}
    if reply.get("tool_calls"):
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "name": tc["name"],
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["args"], ensure_ascii=False),
                },
            }
            for tc in reply["tool_calls"]
        ]
    return msg


def run_helpdesk_agent(
    question: str,
    llm_client: Any,
    budget: int = 6,
    max_repeat: int = 3,
) -> AgentResult:
    """Chạy đầy đủ pipeline: Phân loại ý định (Pydantic) -> Vòng lặp Agent có budget & loop detector."""
    trace: list[str] = []

    # Chặng 0: Phân loại ý định ra JSON có schema Pydantic (Tính năng 1)
    intent_result, intent_trace = classify_intent(question, llm_client)
    trace.extend(intent_trace)

    # Chặng 1: Dựng ngữ cảnh ban đầu
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{SYSTEM_PROMPT}\n"
                f"Thông tin phân loại ý định ban đầu: {intent_result.model_dump_json(ensure_ascii=False)}"
            ),
        },
        {"role": "user", "content": question},
    ]

    detector = LoopDetector(max_same_action=max_repeat, max_same_observation=max_repeat)

    # Chặng 2..5: Vòng lặp Agent với điều kiện dừng ngân sách bước (s1_03) và phát hiện lặp (s1_04)
    for step in range(1, budget + 1):
        reply = llm_client.chat(messages, TOOL_SCHEMAS)
        messages.append(_format_assistant_message(reply))

        tool_calls = reply.get("tool_calls") or []
        if not tool_calls:
            final_text = (reply.get("content") or "").strip()
            trace.append(f"[Step {step}/{budget}] FINAL ANSWER -> dừng (completed).")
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
            tool_name = call["name"]
            tool_args = call.get("args") or {}
            trace.append(
                f"[Step {step}/{budget}] MODEL -> {tool_name}({json.dumps(tool_args, ensure_ascii=False)})"
            )

            # Kiểm tra bộ phát hiện lặp hành động trước khi thực thi (s1_04)
            is_action_loop, loop_msg = detector.check_action(tool_name, tool_args)
            if is_action_loop:
                trace.append(f"[Step {step}/{budget}] STOP (loop_detected) -> {loop_msg}")
                handoff_answer = (
                    "Xin lỗi bạn, hệ thống đã thử tra cứu nhưng không tìm thấy thông tin phù hợp "
                    "và đã dừng sớm để tránh lặp vô hạn. Yêu cầu của bạn đang được chuyển cho "
                    "nhân viên hỗ trợ NovaGear Outdoor kiểm tra trực tiếp."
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
            obs_json = json.dumps(observation, ensure_ascii=False)
            trace.append(f"[Step {step}/{budget}] TOOL RESULT -> {obs_json}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": tool_name,
                    "content": obs_json,
                }
            )

            # Kiểm tra bộ phát hiện lặp observation
            is_obs_loop, obs_loop_msg = detector.check_observation(observation)
            if is_obs_loop:
                trace.append(f"[Step {step}/{budget}] STOP (loop_detected) -> {obs_loop_msg}")
                handoff_answer = (
                    "Hệ thống nhận thấy kết quả tra cứu không có tiến triển mới sau nhiều lần thử. "
                    "Yêu cầu đã được ghi nhận và chuyển cho nhân viên NovaGear Outdoor hỗ trợ."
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

    # Hết ngân sách bước (Kiểu dừng 2 - Slide 70)
    trace.append(f"[Step {budget}/{budget}] STOP (budget_exhausted) -> Đã chạm trần {budget} bước.")
    return AgentResult(
        question=question,
        intent=intent_result,
        final_answer=(
            f"Hệ thống đã chạm giới hạn ngân sách {budget} bước mà chưa hoàn tất câu trả lời. "
            "Yêu cầu của bạn đã được lưu log và chuyển cho nhân viên hỗ trợ."
        ),
        stop_reason="budget_exhausted",
        steps_used=budget,
        budget=budget,
        trace=trace,
    )
