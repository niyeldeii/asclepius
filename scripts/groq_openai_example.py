import os
from openai import OpenAI


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("Missing GROQ_API_KEY env var")

    model = os.environ.get("GROQ_MODEL", "moonshotai/kimi-k2-instruct-0905")

    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Reply with exactly 5 words: hello from Groq."}
        ],
        temperature=0,
    )

    print(completion.choices[0].message.content)


if __name__ == "__main__":
    main()
