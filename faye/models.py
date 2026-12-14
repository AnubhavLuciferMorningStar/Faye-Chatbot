"""Builds the chat model and the embedding model from settings.

Two providers are supported for each: "bedrock" (Amazon Bedrock, for example
Ergo for chat and Titan for embeddings) and "ollama" (local). Model ids and the
region come from .env, nothing is chosen here.
"""
from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .config import PROVIDERS, Settings


def build_llm(settings: Settings) -> BaseChatModel:
    optional: dict[str, Any] = {}
    if settings.llm_temperature is not None:
        optional["temperature"] = settings.llm_temperature

    if settings.llm_provider == "bedrock":
        from langchain_aws import ChatBedrockConverse

        if settings.aws_profile:
            optional["credentials_profile_name"] = settings.aws_profile
        return ChatBedrockConverse(model=settings.llm_model, region_name=settings.aws_region, **optional)

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        if settings.ollama_base_url:
            optional["base_url"] = settings.ollama_base_url
        return ChatOllama(model=settings.llm_model, reasoning=settings.llm_reasoning, **optional)

    raise RuntimeError(f"LLM_PROVIDER must be one of: {', '.join(PROVIDERS)}")


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "bedrock":
        from langchain_aws import BedrockEmbeddings

        extra: dict[str, Any] = {}
        if settings.aws_profile:
            extra["credentials_profile_name"] = settings.aws_profile
        return BedrockEmbeddings(model_id=settings.embedding_model, region_name=settings.aws_region, **extra)

    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        extra = {"base_url": settings.ollama_base_url} if settings.ollama_base_url else {}
        return OllamaEmbeddings(model=settings.embedding_model, **extra)

    raise RuntimeError(f"EMBEDDING_PROVIDER must be one of: {', '.join(PROVIDERS)}")
