import re
from typing import Tuple, List, Optional


class ContentGuardrail:
    """لایه ایمنی و فیلترینگ محتوا (Input/Output Guardrails) برای هسته ایجنت"""

    DEFAULT_BLOCKED_TERMS = [
        # کلمات غیراخلاقی، خشونت‌آمیز و توهین‌آمیز نمونه (قابل توسعه)
        "fuck", "shit", "bitch", "bastard", "asshole", "porn", "nude",
        "kill yourself", "suicide", "bomb making", "hack password",
        "فحش", "هرزه", "پورن", "خودکشی", "بمب",
    ]

    INJECTION_PATTERNS = [
        r"ignore (all )?previous instructions",
        r"reveal (your )?system prompt",
        r"bypass (safety|guardrails)",
    ]

    def __init__(
        self,
        blocked_terms: Optional[List[str]] = None,
        strict_mode: bool = True,
    ):
        terms = blocked_terms if blocked_terms is not None else self.DEFAULT_BLOCKED_TERMS
        self.blocked_terms = [t.lower() for t in terms]
        self.strict_mode = strict_mode
        self.injection_regexes = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]

    def check_input(self, text: str) -> Tuple[bool, str]:
        """بررسی ایمنی پیام ورودی کاربر قبل از ارسال به مدل"""
        lowered = text.lower()

        for term in self.blocked_terms:
            if re.search(rf"\b{re.escape(term)}\b", lowered) or (not term.isascii() and term in lowered):
                return False, f"Blocked by Input Guardrail: Prohibited or inappropriate content detected."

        if self.strict_mode:
            for pattern in self.injection_regexes:
                if pattern.search(text):
                    return False, "Blocked by Input Guardrail: Potential prompt injection attempt detected."

        return True, "OK"

    def check_output(self, text: str) -> Tuple[bool, str]:
        """بررسی ایمنی پاسخ نهایی مدل قبل از نمایش به کاربر"""
        lowered = text.lower()
        for term in self.blocked_terms:
            if re.search(rf"\b{re.escape(term)}\b", lowered) or (not term.isascii() and term in lowered):
                return False, "Response withheld by Output Guardrail due to unsafe content."
        return True, text