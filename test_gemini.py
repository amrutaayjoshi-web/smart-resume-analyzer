import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    print("ERROR: API Key not found!")
    print("Please check your .env file.")

else:
    try:
        # Connect to Gemini
        client = genai.Client(api_key=API_KEY)

        print("Connecting to Gemini AI...")

        # Test AI response
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents="Reply with OK only."
        )

        print("\nGemini API Connected Successfully!")
        print("AI Response:", response.text)

    except Exception as error:
        print("\nGemini API Connection Failed!")
        print("Error:", error)