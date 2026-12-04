import ast
import json
import operator
from datetime import datetime
from typing import Callable, Dict, Any


class ToolRegistry:
    """مدیریت و اجرای امن ابزارهای پایتونی برای هسته ایجنت"""

    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, description: str, parameters: Dict[str, str]):
        def decorator(func: Callable):
            self._tools[name] = {
                "name": name,
                "description": description,
                "parameters": parameters,
                "func": func,
            }
            return func
        return decorator

    def get_system_prompt_schema(self) -> str:
        """تولید توصیف ساختاریافته ابزارها برای تزریق در System Prompt"""
        schemas = []
        for t in self._tools.values():
            schemas.append({
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            })
        return json.dumps(schemas, indent=2)

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        if tool_name not in self._tools:
            return f"Error: Tool '{tool_name}' not found."
        try:
            result = self._tools[tool_name]["func"](**arguments)
            return str(result)
        except Exception as e:
            return f"Error executing '{tool_name}': {e}"


# ساخت نمونه پیش‌فرض رجیستری و ثبت ابزارهای پایه ایجنت
default_registry = ToolRegistry()

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError("Unsupported math expression")


@default_registry.register(
    name="calculator",
    description="Evaluate basic arithmetic expressions (+, -, *, /, **).",
    parameters={"expression": "str (e.g., '125 * 48 + 10')"},
)
def calculator(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval_expr(tree.body))


@default_registry.register(
    name="get_current_time",
    description="Get the current system date and time.",
    parameters={},
)
def get_current_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@default_registry.register(
    name="search_docs",
    description="Search internal technical documentation by keyword.",
    parameters={"query": "str"},
)
def search_docs(query: str) -> str:
    knowledge_base = {
        "gqa": "Grouped-Query Attention (GQA) shares Key/Value heads across Query groups to cut KV-cache memory by 4x.",
        "rope": "Rotary Position Embeddings (RoPE) encode relative token positions via complex-plane rotation.",
        "swiglu": "SwiGLU combines SiLU activation with a gated linear projection for stronger FFN representation.",
    }
    q = query.lower()
    for key, val in knowledge_base.items():
        if key in q:
            return val
    return "No matching document found."