from prompt2pages import huggingface


def test_explicit_hf_token_has_precedence(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "primary-secret")
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "alternate-secret")
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "saved-secret")

    assert huggingface.get_hf_token() == "primary-secret"


def test_alternate_env_token_is_supported(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_TOKEN", "alternate-secret")

    assert huggingface.get_hf_token() == "alternate-secret"


def test_saved_hf_cli_token_is_fallback(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "saved-secret")

    assert huggingface.get_hf_token() == "saved-secret"
