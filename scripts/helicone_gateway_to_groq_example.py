import os
from openai import OpenAI


def main():
    helicone_key = os.environ.get("HELICONE_API_KEY")
    groq_key = os.environ.get("GROQ_API_KEY")

    if not helicone_key:
        raise SystemExit("Missing HELICONE_API_KEY env var")
    if not groq_key:
        raise SystemExit("Missing GROQ_API_KEY env var (required for Groq upstream auth)")

    model = os.environ.get("GROQ_MODEL", "moonshotai/kimi-k2-instruct-0905")

    client = OpenAI(
        api_key=groq_key,
        base_url=os.environ.get("HELICONE_GATEWAY_BASE_URL", "https://gateway.helicone.ai/v1"),
        default_headers={
            "Helicone-Auth": f"Bearer {helicone_key}",
            "Helicone-Target-Url": os.environ.get("HELICONE_TARGET_URL", "https://api.groq.com"),
            "Helicone-Target-Provider": "Groq",
        },
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Reply with exactly 1 word: hi"}
        ],
        temperature=0,
    )

    print(completion.choices[0].message.content)


if __name__ == "__main__":
    main()
