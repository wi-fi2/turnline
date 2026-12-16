"""Record the replies the keyless demo answers from (one live LLM call per prompt, run once).

GROQ_API_KEY=... python scripts/record_demo_replies.py
"""

import asyncio

from turnline.llm import SYSTEM_PROMPT, RecordedLLM

PROMPTS = [
    "Hi, what can you do?",
    "What's a good way to keep basil fresh?",
    "Can you tell me a fun fact about space?",
    "How do I make a cup of masala chai?",
    "What's the difference between weather and climate?",
    "Give me a quick tip for a job interview.",
    "How long should I boil an egg?",
    "Why is the sky blue?",
    "Can you recommend a short book to read this weekend?",
]


async def main() -> None:
    llm = RecordedLLM("recordings/llm", mode="auto")
    for p in PROMPTS:
        text = "".join([d async for d in llm.stream([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}])])
        print(f"[{llm.last_source}] {p} -> {text}")


if __name__ == "__main__":
    asyncio.run(main())
