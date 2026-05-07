import os
from dotenv import load_dotenv
from openai import OpenAI
import anthropic
from groq import Groq

# Load keys from .env
load_dotenv()

# Check all keys are present before doing anything
required_keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"]
for key in required_keys:
    if not os.getenv(key):
        raise ValueError(f"Missing key: {key} — check your .env file")

print("All keys loaded successfully\n")

#PROMPT =    "Explain what a large language model is in exactly 2 sentences. The first sentence must be under 10 words. Do not use the word 'artificial'."
PROMPT = """Return ONLY a JSON object with these exact fields, nothing else:
{
  "definition": "one sentence definition",
  "use_cases": ["use case 1", "use case 2", "use case 3"],
  "token_size": "small/medium/large"
}"""
# --- OpenAI ---
print("=" * 40)
print("GPT-4o (OpenAI)")
print("=" * 40)
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
openai_response = openai_client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": PROMPT}]
)
print(openai_response.choices[0].message.content)
print(f"\nTokens used: {openai_response.usage.total_tokens}\n")

# --- Anthropic ---
print("=" * 40)
print("Claude (Anthropic)")
print("=" * 40)
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
anthropic_response = anthropic_client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=200,
    messages=[{"role": "user", "content": PROMPT}]
)
print(anthropic_response.content[0].text)
print(f"\nTokens used: {anthropic_response.usage.input_tokens + anthropic_response.usage.output_tokens}\n")

# --- Groq ---
print("=" * 40)
print("Llama 3 (Groq)")
print("=" * 40)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
groq_response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": PROMPT}]
)
print(groq_response.choices[0].message.content)
print(f"\nTokens used: {groq_response.usage.total_tokens}\n")

print("=" * 40)
print("Done — all 3 providers responded successfully")
print("=" * 40)