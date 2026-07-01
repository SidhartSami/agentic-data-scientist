"""Environment loading, paths, and the chat-model factory.

Provider resolution:
  1. ``LLM_PROVIDER`` env var (``anthropic`` | ``openai``) if set
  2. else detect ``ANTHROPIC_AUTH_TOKEN`` / ``ANTHROPIC_API_KEY`` → Anthropic
  3. else fall back to OpenAI-compatible (works with OpenAI, MiniMax,
     vLLM, llama.cpp, anything speaking the OpenAI HTTP shape)
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT / ".env")

ROOT_DIR: Path = _ROOT
DATA_DIR: Path = ROOT_DIR / "data"
SAMPLE_DIR: Path = DATA_DIR / "sample"
SAMPLE_CSV: Path = SAMPLE_DIR / "telco_churn.csv"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
PROMPTS_DIR: Path = ROOT_DIR / "prompts"
SYSTEM_PROMPT_FILE: Path = PROMPTS_DIR / "system.md"

SAMPLE_DATASETS: list[dict[str, str]] = [
    {
        "file": "telco_churn.csv",
        "label": "Telco Churn (7043 rows, classification)",
        "target": "Churn",
        "kind": "classification",
    },
    {
        "file": "banknote.csv",
        "label": "Banknote Authentication (1372 rows, classification)",
        "target": "class",
        "kind": "classification",
    },
    {
        "file": "heart_disease.csv",
        "label": "Heart Disease (303 rows, classification)",
        "target": "target",
        "kind": "classification",
    },
    {
        "file": "titanic.csv",
        "label": "Titanic Survival (891 rows, classification)",
        "target": "Survived",
        "kind": "classification",
    },
    {
        "file": "wine_quality.csv",
        "label": "Wine Quality (1599 rows, regression/classification)",
        "target": "quality",
        "kind": "regression",
    },
]

OUTPUTS_DIR.mkdir(exist_ok=True)


def _resolve_api_key() -> str | None:
    override = os.environ.get("JDS_API_KEY_OVERRIDE")
    if override:
        return override
    val = os.environ.get("API_KEY")
    if val and not val.startswith("sk-replace"):
        return val
    return None


def get_api_key() -> str | None:
    if _resolve_api_key():
        return _resolve_api_key()
    if os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ.get("OPENAI_API_KEY")
    return None


def _require_any_key() -> None:
    if get_api_key():
        return
    raise RuntimeError(
        "No API key configured. Set API_KEY (or ANTHROPIC_AUTH_TOKEN / "
        "OPENAI_API_KEY) in .env, or paste one in the sidebar."
    )


def get_anthropic_key() -> str | None:
    override = os.environ.get("JDS_API_KEY_OVERRIDE")
    if override:
        return override
    return os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")


def get_anthropic_base_url() -> str | None:
    return os.environ.get("ANTHROPIC_BASE_URL")


def get_openai_key() -> str | None:
    override = os.environ.get("JDS_API_KEY_OVERRIDE")
    if override:
        return override
    val = os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY")
    if val and not val.startswith("sk-replace"):
        return val
    return None


def get_base_url() -> str:
    return os.environ.get("API_BASE_URL", "https://api.openai.com/v1").rstrip("/")


def get_model_name() -> str:
    return os.environ.get("MODEL_NAME", "gpt-4o-mini")


def get_anthropic_model() -> str:
    return (
        os.environ.get("ANTHROPIC_MODEL")
        or os.environ.get("MODEL_NAME")
        or "claude-3-5-sonnet-latest"
    )


def get_llm_provider() -> str:
    forced = os.environ.get("LLM_PROVIDER", "").lower().strip()
    if forced in ("anthropic", "openai"):
        return forced
    if get_anthropic_key():
        return "anthropic"
    if get_openai_key():
        return "openai"
    return "openai"


def get_max_iterations() -> int:
    return int(os.environ.get("MAX_AGENT_ITERATIONS", "20"))


def get_dashboard_port() -> int:
    return int(os.environ.get("DASHBOARD_PORT", "8502"))


def get_main_app_port() -> int:
    return int(os.environ.get("MAIN_APP_PORT", "8501"))


def get_llm(temperature: float = 0.2) -> BaseChatModel:
    provider = get_llm_provider()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs: dict = {
            "api_key": get_anthropic_key(),
            "model": get_anthropic_model(),
            "temperature": temperature,
            "max_retries": 2,
            "timeout": 120,
        }
        base = get_anthropic_base_url()
        if base:
            kwargs["base_url"] = base
        return ChatAnthropic(**kwargs)

    from langchain_openai import ChatOpenAI

    key = get_openai_key() or _require_any_key() or "sk-missing"
    return ChatOpenAI(
        api_key=key,
        base_url=get_base_url(),
        model=get_model_name(),
        temperature=temperature,
        max_retries=2,
        timeout=120,
    )


def load_system_prompt() -> str:
    return SYSTEM_PROMPT_FILE.read_text(encoding="utf-8")
