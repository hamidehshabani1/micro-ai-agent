from openai import OpenAI

# تنظیم کلاینت برای اتصال به سرور لوکال (دقیقاً مشابه تنظیمات OpenClaw)
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-dummy-key",
)

def main():
    prompt = "Write a Python function to check if a number is even or odd."
    print(f"Sending prompt to local API: '{prompt}'\n")

    response = client.chat.completions.create(
        model="micro-ai-agent-code-sft",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=80,
    )

    print("--- Model Response ---")
    print(response.choices[0].message.content)

if __name__ == "__main__":
    main()