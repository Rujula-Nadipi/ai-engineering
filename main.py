import os
import json
import re
from dotenv import load_dotenv
from openai import OpenAI
import anthropic
from groq import Groq

load_dotenv()

required_keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY"]
for key in required_keys:
    if not os.getenv(key):
        raise ValueError(f"Missing key: {key} — check your .env file")

print("All keys loaded successfully\n")

def extract_json(response_text):
    # Strip markdown code fences if present
    cleaned = re.sub(r'```json|```', '', response_text).strip()
    return json.loads(cleaned)

#PROMPT = """Return ONLY a JSON object with these exact fields, nothing else:
#{
#  "definition": "one sentence definition",
#  "use_cases": ["use case 1", "use case 2", "use case 3"],
#  "token_size": "small/medium/large"
#}"""
PROMPT = """You are an AI assistant. Return ONLY a JSON object, no other text.
Topic: Large Language Models

{
  "definition": "one sentence definition of the topic",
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
raw = openai_response.choices[0].message.content
print("Raw response:", raw)
try:
    parsed = extract_json(raw)
    print("Parsed definition:", parsed["definition"])
    print("Parsed use_cases:", parsed["use_cases"])
    print("JSON parse: SUCCESS")
except Exception as e:
    print(f"JSON parse: FAILED — {e}")
print(f"Tokens used: {openai_response.usage.total_tokens}\n")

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
raw = anthropic_response.content[0].text
print("Raw response:", raw)
try:
    parsed = extract_json(raw)
    print("Parsed definition:", parsed["definition"])
    print("Parsed use_cases:", parsed["use_cases"])
    print("JSON parse: SUCCESS")
except Exception as e:
    print(f"JSON parse: FAILED — {e}")
print(f"Tokens used: {anthropic_response.usage.input_tokens + anthropic_response.usage.output_tokens}\n")

# --- Groq ---
print("=" * 40)
print("Llama 3 (Groq)")
print("=" * 40)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
groq_response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": PROMPT}]
)
raw = groq_response.choices[0].message.content
print("Raw response:", raw)
try:
    parsed = extract_json(raw)
    print("Parsed definition:", parsed["definition"])
    print("Parsed use_cases:", parsed["use_cases"])
    print("JSON parse: SUCCESS")
except Exception as e:
    print(f"JSON parse: FAILED — {e}")
print(f"Tokens used: {groq_response.usage.total_tokens}\n")