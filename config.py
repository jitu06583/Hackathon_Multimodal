"""Configuration loader for Multimodal Design Analysis Suite."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # OpenRouter (preferred)
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_MODEL: str = os.getenv(
        "OPENROUTER_MODEL",
        # Full OpenRouter model slug required — bare "Qwen2.5-VL" is rejected by the API.
        # Alternatives: "meta-llama/llama-3.2-11b-vision-instruct:free"
        #               "google/gemini-flash-1.5"
        "qwen/qwen2.5-vl-72b-instruct",
    )
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    # Fallback providers
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # HuggingFace for embeddings
    HF_TOKEN: str = os.getenv("HF_TOKEN", "")

    # Search
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # Chroma persistence
    CHROMA_PERSIST_DIR: str = os.path.join(os.path.dirname(__file__), "outputs", "chroma_db")

    # Sample data
    SAMPLE_DATA_PATH: str = os.path.join(
        os.path.dirname(__file__), "sample_data", "reference_designs.json"
    )

    @classmethod
    def get_llm_provider(cls) -> str:
        """Return the active LLM provider based on available keys."""
        if cls.OPENROUTER_API_KEY:
            return "openrouter"
        if cls.OPENAI_API_KEY:
            return "openai"
        if cls.GEMINI_API_KEY:
            return "gemini"
        return "none"

    @classmethod
    def has_search(cls) -> bool:
        return bool(cls.TAVILY_API_KEY)

    @classmethod
    def has_embedments(cls) -> bool:
        """sentence-transformers works offline; HF_TOKEN only needed for gated models."""
        return True


config = Config()
