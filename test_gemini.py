import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import errors

# Model to use: a fast Gemini Flash model. Change this if it's not available.
MODEL = "gemini-3.5-flash"

# Load environment variables from the .env file in this folder.
load_dotenv()

# Read the API key and stop with a clear message if it's missing (never print the key).
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: GEMINI_API_KEY is not set. Add it to your .env file.")
    sys.exit(1)

# Create the Gemini client.
client = genai.Client(api_key=api_key)

# Send the prompt and print the reply. If the model isn't found, list available models.
try:
    response = client.models.generate_content(
        model=MODEL,
        contents="In one sentence, what does a real estate developer do?",
    )
    print(response.text)
except errors.ClientError as e:
    if e.code == 404:
        print(f"Model '{MODEL}' was not found. Available models:")
        for m in client.models.list():
            print(" -", m.name)
        sys.exit(1)
    raise
