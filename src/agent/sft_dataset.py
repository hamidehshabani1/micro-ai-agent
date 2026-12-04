import json
from typing import List, Dict
from src.agent.tools import default_registry


def generate_agent_sft_samples() -> List[Dict[str, str]]:
    """تولید نمونه‌های آموزشی ساختاریافته برای Fine-Tuning مدل روی الگوی Tool Calling"""
    system_prompt = (
        "You are a helpful AI Agent equipped with external tools.\n"
        f"Available tools:\n{default_registry.get_system_prompt_schema()}\n\n"
        'When you need a tool, output ONLY: <tool_call>{"name": "<tool_name>", "arguments": {<args>}}</tool_call>'
    )

    conversations = [
        {
            "user": "What is 148 * 27 + 95?",
            "tool_call": '{"name": "calculator", "arguments": {"expression": "148 * 27 + 95"}}',
            "observation": "4091",
            "final": "The result of 148 * 27 + 95 is 4091.",
        },
        {
            "user": "How does GQA save memory in large language models?",
            "tool_call": '{"name": "search_docs", "arguments": {"query": "gqa"}}',
            "observation": "Grouped-Query Attention (GQA) shares Key/Value heads across Query groups to cut KV-cache memory by 4x.",
            "final": "Grouped-Query Attention (GQA) shares Key and Value heads across multiple Query groups, reducing KV-cache memory usage by 4x.",
        },
        {
            "user": "What is the current system date and time?",
            "tool_call": '{"name": "get_current_time", "arguments": {}}',
            "observation": "2026-12-04 14:30:00",
            "final": "The current system date and time is 2026-12-04 14:30:00.",
        },
    ]

    formatted_samples = []
    for item in conversations:
        full_trace = (
            f"<system>\n{system_prompt}\n</system>\n"
            f"<user>\n{item['user']}\n</user>\n"
            f"<assistant>\n<tool_call>{item['tool_call']}</tool_call>\n</assistant>\n"
            f"<observation>\n{item['observation']}\n</observation>\n"
            f"<assistant>\n{item['final']}\n</assistant>"
        )
        formatted_samples.append({"text": full_trace})

    return formatted_samples


if __name__ == "__main__":
    samples = generate_agent_sft_samples()
    print(f"Generated {len(samples)} structured Agent SFT trajectories.\n")
    print("--- Sample 1 Trajectory ---")
    print(samples[0]["text"])