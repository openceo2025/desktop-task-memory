import math

import pytest
from PIL import Image

from r10a.embedding import EmbeddingServer, EmbeddingUnavailable, LocalEmbedder, MODEL_FILENAME, MODEL_ID


def test_text_and_image_use_nested_multimodal_request_and_fixed_space(monkeypatch):
    calls = []
    def request(url, payload=None, timeout=30):
        calls.append((url, payload))
        if url.endswith("/props"):
            return {"model_path": MODEL_FILENAME, "modalities": {"vision": True, "audio": True}}
        return {"data": [{"embedding": [2.] + [0.] * 767}]}
    monkeypatch.setattr("r10a.embedding._request", request)
    embedder = LocalEmbedder()
    found = embedder.encode("青いボタン", image=Image.new("RGB", (30, 20), "blue"))
    assert len(found) == 768 and found[0] == 1.
    assert embedder.model_id == MODEL_ID
    payload = calls[-1][1]
    assert "image_data" not in payload
    assert payload["input"][0]["content"][0]["text"].endswith("青いボタン")
    assert payload["input"][0]["content"][1]["type"] == "image_url"


@pytest.mark.parametrize("bad", [[0.] * 768, [float("nan")] * 768, [1.] * 512])
def test_invalid_embeddings_are_not_silently_indexed(monkeypatch, bad):
    def request(url, payload=None, timeout=30):
        return {"model_path": MODEL_FILENAME} if url.endswith("/props") else {"data": [{"embedding": bad}]}
    monkeypatch.setattr("r10a.embedding._request", request)
    with pytest.raises(EmbeddingUnavailable):
        LocalEmbedder().encode("save")


def test_wrong_model_cannot_share_embedding_space(monkeypatch):
    monkeypatch.setattr("r10a.embedding._request", lambda *args, **kwargs: {"model_path": "other.gguf"})
    with pytest.raises(EmbeddingUnavailable, match="identity"):
        LocalEmbedder().encode("save")


def test_image_requires_actual_vision_encoder(monkeypatch):
    monkeypatch.setattr("r10a.embedding._request", lambda *args, **kwargs: {"model_path": MODEL_FILENAME})
    with pytest.raises(EmbeddingUnavailable, match="image encoder"):
        LocalEmbedder().encode(image=Image.new("RGB", (20, 20)))


def test_empty_and_remote_inputs_are_refused():
    with pytest.raises(ValueError):
        LocalEmbedder("http://example.com")
    with pytest.raises(ValueError):
        LocalEmbedder().encode()


def test_existing_server_is_shared_not_owned(tmp_path, monkeypatch):
    monkeypatch.setattr("r10a.embedding._request", lambda *args, **kwargs: {"model_path": MODEL_FILENAME})
    server = EmbeddingServer(tmp_path)
    assert server.start()["owned"] is False
    server.close()
    assert server.process is None
