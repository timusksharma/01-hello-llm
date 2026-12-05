import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types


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

    # 4. Initialize in-memory conversation history using Gemini SDK Content objects
    conversation_history: list[types.Content] = []

    # 5. Start an interactive loop with conversation memory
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

        # Build the current user message in official Gemini SDK format
        current_user_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_input)],
        )

        # Send history + current message, but only save to history if the reply succeeds
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=conversation_history + [current_user_message],
            )
            reply_text = (response.text or "").strip()

            # Handle empty or model-blocked responses without polluting history
            if not reply_text:
                print(
                    "\nGemini: (No response returned — the reply was empty or blocked. This turn was not saved.)"
                )
                continue

            print(f"\nGemini: {reply_text}")

            # Save both user message and model reply only after a valid response
            conversation_history.append(current_user_message)
            conversation_history.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=reply_text)],
                )
            )

            # Display token usage metadata safely if available
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                prompt_tokens = (
                    usage.prompt_token_count
                    if usage.prompt_token_count is not None
                    else "N/A"
                )
                output_tokens = (
                    usage.candidates_token_count
                    if usage.candidates_token_count is not None
                    else "N/A"
                )
                total_tokens = (
                    usage.total_token_count
                    if usage.total_token_count is not None
                    else "N/A"
                )
                print(
                    f"[Usage] Input (prompt_token_count): {prompt_tokens} | "
                    f"Output (candidates_token_count): {output_tokens} | "
                    f"Total (total_token_count): {total_tokens}"
                )
            else:
                print("[Usage] Token usage metadata unavailable for this response.")

            print(f"[Context] Messages in conversation_history: {len(conversation_history)}")
        except Exception as exc:
            print(f"API request failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
