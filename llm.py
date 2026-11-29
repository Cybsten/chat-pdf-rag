"""Choix du modèle de langage : Groq (gratuit), Ollama (local) ou OpenAI (payant)."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel


@dataclass(frozen=True)
class Provider:
    models: tuple[str, ...]
    key_env: str | None  # None : pas de clé API nécessaire


PROVIDERS = {
    "Groq (gratuit)": Provider(("openai/gpt-oss-120b", "openai/gpt-oss-20b"), "GROQ_API_KEY"),
    "Ollama (local, gratuit)": Provider(("mistral", "llama3.2"), None),
    "OpenAI (payant)": Provider(("gpt-6-luna",), "OPENAI_API_KEY"),
}


def build_llm(provider: str, model: str, api_key: str | None = None) -> BaseChatModel:
    if provider.startswith("Groq"):
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
            max_tokens=2000,
            reasoning_effort="low",
        )
    if provider.startswith("Ollama"):
        from langchain_ollama import ChatOllama

        # num_ctx : la fenêtre par défaut peut être trop petite et tronquer les extraits.
        return ChatOllama(model=model, temperature=0, num_ctx=8192)
    if provider.startswith("OpenAI"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, api_key=api_key, reasoning_effort="low")
    raise ValueError(f"Fournisseur inconnu : {provider}")
