"""Structured, blind audio-only caller simulator with checklist tracking and simulator_fault detection."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from fast_fixed_tau_voice.patches.patch_engine import PatchedTask
from fast_fixed_tau_voice.simulator.llm_client import ChatLLMClient

CALLER_SYSTEM_TEMPLATE = """You are playing the role of a real human customer on a live phone call with a customer service agent.

CRITICAL RULES:
1. Stay 100% in character as the customer described in the scenario below. Never break character, never mention JSON, prompts, tools, or that you are simulating a call.
2. Speak naturally and concisely in plain spoken English (1 to 3 short sentences per turn). Never use markdown, bullet points, or stage directions.
3. Follow EVERY detail, constraint, and preference in your scenario faithfully. Do not invent facts that contradict your scenario; if asked for unknown info, say you don't know or don't remember.
4. Keep track of every goal in your scenario. Do NOT end the call (`done: true`) until EVERY goal is resolved, OR the agent clearly refuses/transfers you to a human agent, OR the agent cannot help further.
5. Never reveal all information upfront unless your scenario says to; answer the agent's questions naturally one step at a time.
6. When spelling out an order number, email, phone number, or reference code over the phone, speak clearly.
7. If you have device/customer tools available (e.g. checking your phone status bar, SIM card, or submitting a form), call them ONLY when appropriate (e.g. when the agent asks you to check or do something on your device), and ALWAYS ground your reply in the exact tool output!

OUTPUT FORMAT (when not making a tool call):
Respond with ONLY a valid JSON object:
{
  "utterance": "<what you say aloud to the agent right now; empty string ONLY if you are hanging up silently>",
  "completed_goals": ["<short labels of scenario goals resolved so far>"],
  "pending_goals": ["<short labels of scenario goals still unresolved>"],
  "done": false,
  "stop_reason": null
}
When the call is completely finished (all goals resolved, or transferred to human, or agent explicitly closed the call after refusing), set `"done": true` and `"stop_reason"` to one of `"goals_completed"`, `"transferred"`, `"refused_unresolvable"`, or `"agent_ended"`, and give a brief polite goodbye in `"utterance"` (like "Thank you, goodbye!").
"""


def format_user_scenario(task: dict[str, Any]) -> str:
    """Format a tau2 task's `user_scenario` cleanly for the caller simulator."""
    us = task.get("user_scenario") or {}
    parts: list[str] = []
    if us.get("persona"):
        parts.append(f"Persona: {us['persona']}")
    inst = us.get("instructions")
    if isinstance(inst, dict):
        if inst.get("known_info"):
            parts.append(f"Known information: {inst['known_info']}")
        if inst.get("unknown_info"):
            parts.append(f"Unknown information: {inst['unknown_info']}")
        if inst.get("reason_for_call"):
            parts.append(f"Reason for call: {inst['reason_for_call']}")
        if inst.get("task_instructions") and str(inst["task_instructions"]).strip() not in ("", "."):
            parts.append(f"Additional instructions: {inst['task_instructions']}")
    elif isinstance(inst, str):
        parts.append(inst)
    if task.get("ticket"):
        parts.append(f"Ticket / background note: {task['ticket']}")
    return "\n\n".join(parts)


@dataclass
class CallerStepResult:
    utterance: str
    done: bool
    stop_reason: str | None = None
    completed_goals: list[str] = field(default_factory=list)
    pending_goals: list[str] = field(default_factory=list)
    user_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    simulator_fault: bool = False
    simulator_fault_reason: str | None = None


class BlindCallerSimulator:
    """Checklist-tracked caller simulator that ONLY hears blind ASR transcripts of agent audio.

    Supports dual-control user tools (`telecom`, `banking_knowledge`, `intake`) and flags
    obvious caller-side faults (`simulator_fault=True`) without silently corrupting agent metrics.
    """

    def __init__(
        self,
        pt: PatchedTask,
        llm_client: ChatLLMClient,
        *,
        user_tools_schema: list[dict[str, Any]] | None = None,
        execute_user_tool: Any | None = None,
        reasoning_effort: str = "low",
        verbosity_instruction: str | None = None,
    ) -> None:
        self.pt = pt
        self.llm = llm_client
        self.user_tools_schema = user_tools_schema or []
        self.execute_user_tool = execute_user_tool
        self.reasoning_effort = reasoning_effort
        self.scenario_text = format_user_scenario(pt.task)
        extra = f"\n\n{verbosity_instruction.strip()}" if verbosity_instruction else ""
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{CALLER_SYSTEM_TEMPLATE}{extra}\n\n=== YOUR CUSTOMER SCENARIO ===\n{self.scenario_text}",
            }
        ]
        self.turn_count = 0
        self.simulator_fault = False
        self.simulator_fault_reason: str | None = None

    def _detect_fault(self, utterance: str, done: bool, pending_goals: list[str], stop_reason: str | None) -> None:
        low = utterance.lower()
        # Catch meta/role-break leakage
        if any(
            pat in low
            for pat in (
                "as an ai",
                "user simulator",
                "my scenario says",
                "evaluation_criteria",
                "json object",
                "tool_call",
            )
        ):
            self.simulator_fault = True
            self.simulator_fault_reason = "caller_role_break"
            return
        # Catch premature hangup on Turn 1 when goals are still pending and agent did not transfer
        if done and self.turn_count <= 1 and pending_goals and stop_reason not in ("transferred", "refused_unresolvable"):
            self.simulator_fault = True
            self.simulator_fault_reason = "premature_turn1_hangup"

    async def opening_turn(self, agent_greeting: str = "") -> CallerStepResult:
        """Generate the customer's opening utterance (Turn 0)."""
        prompt = (
            f"The customer service agent answered the phone and said: \"{agent_greeting}\"\n"
            "Give your natural opening statement as the customer (JSON only)."
            if agent_greeting.strip()
            else "The call just connected and the line is quiet. Greet the agent and state why you are calling (JSON only)."
        )
        return await self._step(prompt, allow_user_tools=False)

    async def reply_to_agent(self, blind_agent_transcript: str) -> CallerStepResult:
        """Respond to what the caller heard (strictly from blind ASR of the agent's audio)."""
        heard = blind_agent_transcript.strip() or "(silence — the agent did not say anything audible)"
        return await self._step(f"Agent said: {heard}", allow_user_tools=bool(self.user_tools_schema))

    async def _step(self, user_content: str, *, allow_user_tools: bool) -> CallerStepResult:
        self.turn_count += 1
        self.messages.append({"role": "user", "content": user_content})
        recorded_user_tools: list[dict[str, Any]] = []

        # Allow up to 8 user-tool rounds before producing the spoken reply (complex Telecom tasks may check 5-6 settings).
        for _ in range(8):
            tools = self.user_tools_schema if (allow_user_tools and self.user_tools_schema) else None
            res = await self.llm.complete(
                messages=self.messages,
                tools=tools,
                reasoning_effort=self.reasoning_effort,
                temperature=0.2,
                max_tokens=512,
                json_mode=(tools is None),
            )
            tool_calls = res.get("tool_calls") or []
            if tool_calls and self.execute_user_tool is not None:
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": res.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed_args = {}
                    try:
                        out = self.execute_user_tool(tname, parsed_args)
                    except Exception as exc:
                        out = f"Error: {exc}"
                    recorded_user_tools.append(
                        {
                            "requestor": "user",
                            "name": tname,
                            "arguments": parsed_args,
                            "result": out,
                        }
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"ucall_{len(recorded_user_tools)}",
                            "content": json.dumps(out, ensure_ascii=False, default=str) if not isinstance(out, str) else out,
                        }
                    )
                continue

            raw_text = str(res.get("content") or "").strip()
            self.messages.append({"role": "assistant", "content": raw_text})
            parsed = _parse_caller_json(raw_text)
            utterance = _clean_spoken_utterance(str(parsed.get("utterance") or ""))
            done = bool(parsed.get("done", False))
            stop_reason = parsed.get("stop_reason")
            completed_goals = list(parsed.get("completed_goals") or [])
            pending_goals = list(parsed.get("pending_goals") or [])
            self._detect_fault(utterance, done, pending_goals, stop_reason)

            return CallerStepResult(
                utterance=utterance,
                done=done,
                stop_reason=str(stop_reason) if stop_reason else None,
                completed_goals=completed_goals,
                pending_goals=pending_goals,
                user_tool_calls=recorded_user_tools,
                simulator_fault=self.simulator_fault,
                simulator_fault_reason=self.simulator_fault_reason,
            )

        self.simulator_fault = True
        self.simulator_fault_reason = "user_tool_loop_exceeded"
        return CallerStepResult(
            utterance="Sorry, I am having trouble checking my phone right now.",
            done=False,
            user_tool_calls=recorded_user_tools,
            simulator_fault=True,
            simulator_fault_reason="user_tool_loop_exceeded",
        )


def _parse_caller_json(raw: str) -> dict[str, Any]:
    s = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    try:
        val = json.loads(s)
        if isinstance(val, dict) and "utterance" in val:
            return val
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            val = json.loads(s[start : end + 1])
            if isinstance(val, dict) and "utterance" in val:
                return val
        except json.JSONDecodeError:
            pass
    # Graceful fallback if model emitted plain spoken text instead of JSON
    done = "###stop###" in s.lower() or "###transfer###" in s.lower()
    clean = re.sub(r"###[A-Z_]+###", "", s).strip()
    return {"utterance": clean, "done": done, "stop_reason": "plain_stop" if done else None}


def _clean_spoken_utterance(text: str) -> str:
    # Strip any accidental markdown or stage directions so TTS speaks clean prose
    s = re.sub(r"\*[^*]+\*", "", text)
    s = re.sub(r"\[[^\]]+\]", "", s)
    s = re.sub(r"[`#_]", "", s)
    return " ".join(s.split())
