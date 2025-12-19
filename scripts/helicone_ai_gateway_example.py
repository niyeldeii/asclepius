import os
from openai import OpenAI


def main():
    helicone_key = os.environ.get("HELICONE_API_KEY")
    if not helicone_key:
        raise SystemExit("Missing HELICONE_API_KEY env var")

    client = OpenAI(
        api_key=helicone_key,
        base_url=os.environ.get("HELICONE_BASE_URL", "https://ai-gateway.helicone.ai/v1"),
    )

    model = os.environ.get("HELICONE_MODEL", "gpt-4o-mini")

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": "Hello, how are you?"}
        ],
    )

    print(completion.choices[0].message.content)


if __name__ == "__main__":
    main()
