from __future__ import annotations

from google import genai
from google.genai import errors, types

from src.config import settings
from src.performance import measured

CANDIDATE_MODELS = list(
    dict.fromkeys(
        [
            settings.llm_model,
            settings.fallback_llm_model,
        ]
    )
)


def get_gemini_client() -> genai.Client:
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=25_000),  # 25s max per API call
    )


@measured("llm_generation")
def generate_with_fallback(
    client: genai.Client,
    contents,
    config: types.GenerateContentConfig,
):
    last_err = None
    for model_name in CANDIDATE_MODELS:
        try:
            print(f"[LLM] Calling {model_name}...", flush=True)
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except (errors.ServerError, errors.ClientError) as e:
            print(f"[LLM] {model_name} failed ({e.code}), falling back...", flush=True)
            last_err = e
    raise last_err
