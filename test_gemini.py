import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# Load environment variables from the .env file in this folder.
load_dotenv()

# Model to use: GEMINI_MODEL from .env, or a fast Gemini Flash model if it is not set.
DEFAULT_MODEL = "gemini-3.5-flash"
MODEL = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
REQUEST_TIMEOUT_SECONDS = 60

# The HTTP library google-genai uses raises these when a request times out.
# Depending on the install it is httpx or its fork httpx2, so accept either.
TIMEOUT_ERRORS = [TimeoutError]
try:
    import httpx
    TIMEOUT_ERRORS.append(httpx.TimeoutException)
except ImportError:
    pass
try:
    import httpx2
    TIMEOUT_ERRORS.append(httpx2.TimeoutException)
except ImportError:
    pass
TIMEOUT_ERRORS = tuple(TIMEOUT_ERRORS)

# Read the API key and stop with a clear message if it's missing (never print the key).
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("Error: GEMINI_API_KEY is not set. Add it to your .env file.")
    sys.exit(1)

# Create the Gemini client. Requests with no answer after the timeout fail instead of hanging.
client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),  # milliseconds
)

# Send the prompt and print the reply. If the model isn't found, list available models.
print(f"Using model {MODEL}")
try:
    response = client.models.generate_content(
        model=MODEL,
        contents="In one sentence, what does a real estate developer do?",
    )
    print(response.text)
except TIMEOUT_ERRORS:
    print(f"Gemini did not answer within {REQUEST_TIMEOUT_SECONDS}s. Try again later.")
    sys.exit(1)
except errors.ClientError as e:
    if e.code == 404:
        print(f"Model '{MODEL}' was not found. Set GEMINI_MODEL in .env to one of these:")
        for m in client.models.list():
            print(" -", m.name)
        sys.exit(1)
    raise
