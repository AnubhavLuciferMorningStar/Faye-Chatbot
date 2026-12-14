import pytest

from faye.models import build_embeddings, build_llm


def test_bedrock_chat_model_uses_the_configured_id_and_region(make_settings):
    llm = build_llm(make_settings(LLM_MODEL="global.amazon.ergo-1.0", AWS_REGION="us-west-2"))
    assert type(llm).__name__ == "ChatBedrockConverse"
    assert llm.model_id == "global.amazon.ergo-1.0"
    assert llm.region_name == "us-west-2"


def test_temperature_is_only_sent_when_set(make_settings):
    assert build_llm(make_settings()).temperature is None
    assert build_llm(make_settings(LLM_TEMPERATURE="0.2")).temperature == 0.2


def test_bedrock_embeddings_use_the_configured_id(make_settings):
    emb = build_embeddings(make_settings(EMBEDDING_MODEL="amazon.titan-embed-text-v2:0"))
    assert type(emb).__name__ == "BedrockEmbeddings"
    assert emb.model_id == "amazon.titan-embed-text-v2:0"


def test_providers_can_be_mixed(make_settings):
    pytest.importorskip("langchain_ollama")
    s = make_settings(EMBEDDING_PROVIDER="ollama", EMBEDDING_MODEL="some-embed-model")
    assert type(build_llm(s)).__name__ == "ChatBedrockConverse"
    assert type(build_embeddings(s)).__name__ == "OllamaEmbeddings"


def test_missing_or_wrong_model_settings_fail_clearly(make_settings, monkeypatch):
    with pytest.raises(RuntimeError, match="LLM_PROVIDER must be one of"):
        make_settings(LLM_PROVIDER="somewhere-else")
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    with pytest.raises(RuntimeError, match="AWS_REGION"):
        make_settings(AWS_REGION="")
    with pytest.raises(RuntimeError, match="LLM_MODEL"):
        make_settings(LLM_MODEL="")
