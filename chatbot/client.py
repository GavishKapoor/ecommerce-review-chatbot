"""One shared Gemini client for embeddings and answers."""

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@lru_cache(maxsize=1)
def get_client():
    """Create the Gemini client once. Raise ValueError if the key is missing."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add it to the .env file.")
    from google import genai
    from google.genai import types

    # Gemini is sometimes busy. Try up to 3 times before the user sees an error.
    retry = types.HttpRetryOptions(attempts=3)
    return genai.Client(
        api_key=api_key, http_options=types.HttpOptions(retry_options=retry)
    )
