import os
import sys
from dotenv import load_dotenv
from google import genai


def main() -> None:
    # 1. Load variables from the local .env file into environment variables
    load_dotenv()

    # 2. Read the API key securely from the environment (never hardcode or print it)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        print(
            "Error: GEMINI_API_KEY is missing or still set to the placeholder.\n"
            "Create a .env file from .env.example and add your real Gemini API key.",
            file=sys.stderr,
        )
        sys.exit(1)

    # 3. Initialize the official Google GenAI client
    client = genai.Client(api_key=api_key)

    # 4. Define a simple prompt and send it to the Gemini model
    prompt = "Say hello and explain in two simple sentences what an LLM is."

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents=prompt,
        )
        print("Gemini response:\n")
        print(response.text)
    except Exception as exc:
        print(f"API request failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
