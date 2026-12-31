import os
import json
import urllib.request
from dotenv import load_dotenv

load_dotenv()

MODEL = os.environ.get("LLM_Model","gemini-3.5-flash-lite")
PROMPT = "What is neural network in one sentence ?"

def call_with_sdk():
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        print("Install the SDK: pip install google-genai")
        return

    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL,
        contents=PROMPT,
        config=types.GenerateContentConfig(max_output_tokens=256)
    )
    print(f"SDK response: {response.text}")


def call_raw_http():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY environment variable first")
        return

    host = "generativelanguage" + ".googleapis.com"
    path = f"/v1beta/models/{MODEL}:generateContent"
    url = f"https://{host}{path}"


    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    body = json.dumps({
        "contents": [{"parts": [{"text": PROMPT}]}],
        "generationConfig": {"maxOutputTokens": 256},
    }).encode()

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
        text = result["candidates"][0]["content"]["parts"][0]["text"]
        usage = result.get("usageMetadata", {})

        print(f"Raw HTTP response: {text}")
        print(
            f"Tokens used: {usage.get('promptTokenCount', 0)} in, "
            f"{usage.get('candidatesTokenCount', 0)} out"
        )



if __name__ == "__main__":
    print("=== API Calls ===\n")
    print("1. Using the SDK:")
    call_with_sdk()
    print("\n2. Using raw HTTP:")
    call_raw_http()
