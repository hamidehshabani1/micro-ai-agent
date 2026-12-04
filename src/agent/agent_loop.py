import json
import re
from typing import Callable, List, Dict, Optional
from src.agent.tools import ToolRegistry, default_registry
from src.agent.guardrails import ContentGuardrail


TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class MicroAgent:
    """هسته اجرایی ایجنت با پشتیبانی از Tool Calling، Observation و Guardrails"""

    def __init__(
        self,
        generate_fn: Callable[[str], str],
        registry: ToolRegistry = default_registry,
        guardrail: Optional[ContentGuardrail] = None,
        max_steps: int = 4,
    ):
        self.generate_fn = generate_fn
        self.registry = registry
        self.guardrail = guardrail if guardrail is not None else ContentGuardrail()
        self.max_steps = max_steps

    def build_system_prompt(self) -> str:
        tools_schema = self.registry.get_system_prompt_schema()
        return (
            "You are a helpful AI Agent equipped with external tools.\n"
            "Available tools:\n"
            f"{tools_schema}\n\n"
            "When you need a tool, output ONLY:\n"
            '<tool_call>{"name": "<tool_name>", "arguments": {<args>}}</tool_call>\n'
            "After receiving <observation>...</observation>, provide the final answer."
        )

    @staticmethod
    def parse_tool_call(text: str) -> Optional[Dict]:
        match = TOOL_CALL_PATTERN.search(text)
        if not match:
            return None
        try:
            payload = json.loads(match.group(1))
            if "name" in payload:
                return {
                    "name": payload["name"],
                    "arguments": payload.get("arguments", {}),
                }
        except json.JSONDecodeError:
            return None
        return None

    def run(self, user_query: str, verbose: bool = True) -> str:
        # ۱. بررسی ایمنی ورودی کاربر (Input Guardrail)
        is_safe, reason = self.guardrail.check_input(user_query)
        if not is_safe:
            if verbose:
                print(f"[Guardrail Alert] {reason}")
            return f"I cannot process this request. ({reason})"

        history: List[str] = [
            f"<system>\n{self.build_system_prompt()}\n</system>",
            f"<user>\n{user_query}\n</user>",
        ]

        for step in range(1, self.max_steps + 1):
            prompt = "\n".join(history) + "\n<assistant>\n"
            response = self.generate_fn(prompt).strip()
            history.append(f"<assistant>\n{response}\n</assistant>")

            if verbose:
                print(f"[Agent Step {step}] Model Output: {response}")

            tool_call = self.parse_tool_call(response)
            if not tool_call:
                # ۲. بررسی ایمنی خروجی نهایی مدل (Output Guardrail)
                out_safe, safe_response = self.guardrail.check_output(response)
                return safe_response

            tool_name = tool_call["name"]
            tool_args = tool_call["arguments"]
            observation = self.registry.execute(tool_name, tool_args)

            if verbose:
                print(f"[Agent Step {step}] Executed '{tool_name}' -> Observation: {observation}")

            history.append(f"<observation>\n{observation}\n</observation>")

        return "Max reasoning steps reached without a final answer."