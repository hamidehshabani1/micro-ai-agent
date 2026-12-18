import os
import json

os.makedirs("data", exist_ok=True)

code_samples = [
    {
        "instruction": "Write a Python function to check if a number is even or odd.",
        "code": "def is_even(n: int) -> bool:\n    return n % 2 == 0"
    },
    {
        "instruction": "Write a Python function to calculate the factorial of a number using recursion.",
        "code": "def factorial(n: int) -> int:\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"
    },
    {
        "instruction": "Write a Python function to reverse a string.",
        "code": "def reverse_string(s: str) -> str:\n    return s[::-1]"
    },
    {
        "instruction": "Write a Python function to find the maximum element in a list.",
        "code": "def find_max(nums: list) -> int:\n    if not nums:\n        raise ValueError('List is empty')\n    max_val = nums[0]\n    for num in nums[1:]:\n        if num > max_val:\n            max_val = num\n    return max_val"
    },
    {
        "instruction": "Write a Python function to generate the first n Fibonacci numbers.",
        "code": "def fibonacci(n: int) -> list:\n    if n <= 0:\n        return []\n    seq = [0, 1]\n    while len(seq) < n:\n        seq.append(seq[-1] + seq[-2])\n    return seq[:n]"
    },
    {
        "instruction": "Write a Python function to check if a string is a palindrome.",
        "code": "def is_palindrome(s: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]"
    },
    {
        "instruction": "Write a Python class representing a simple BankAccount with deposit and withdraw methods.",
        "code": "class BankAccount:\n    def __init__(self, balance: float = 0.0):\n        self.balance = balance\n\n    def deposit(self, amount: float):\n        if amount > 0:\n            self.balance += amount\n\n    def withdraw(self, amount: float):\n        if 0 < amount <= self.balance:\n            self.balance -= amount\n        else:\n            raise ValueError('Insufficient funds')"
    },
    {
        "instruction": "Write a Python function to count word frequency in a sentence.",
        "code": "def word_frequency(text: str) -> dict:\n    freq = {}\n    for word in text.lower().split():\n        freq[word] = freq.get(word, 0) + 1\n    return freq"
    },
    {
        "instruction": "Write a Python list comprehension to get squares of all even numbers from 0 to 10.",
        "code": "even_squares = [x ** 2 for x in range(11) if x % 2 == 0]"
    },
    {
        "instruction": "Write a Python function to merge two sorted lists into one sorted list.",
        "code": "def merge_sorted(a: list, b: list) -> list:\n    result = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            result.append(a[i])\n            i += 1\n        else:\n            result.append(b[j])\n            j += 1\n    result.extend(a[i:])\n    result.extend(b[j:])\n    return result"
    },
]

output_path = "data/code_dataset.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for item in code_samples:
        formatted = {
            "text": f"### Instruction:\n{item['instruction']}\n\n### Code:\n```python\n{item['code']}\n```"
        }
        f.write(json.dumps(formatted, ensure_ascii=False) + "\n")

print(f"Created {output_path} with {len(code_samples)} Python coding samples.")