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

    # 4. Start an interactive loop for independent, single-turn questions
    print("Gemini Chatbot ready! Type 'exit' or 'quit' to stop.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        # Skip empty input without calling the API
        if not user_input:
            continue

        # Exit cleanly when the user types 'exit' or 'quit'
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        # Send each question independently (no conversation memory)
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=user_input,
            )
            print(f"\nGemini: {response.text}")
        except Exception as exc:
            print(f"API request failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
