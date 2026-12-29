from types import SimpleNamespace

import pytest

from app.rag.embeddings import LiteLLMEmbeddingService


@pytest.mark.asyncio
async def test_embedding_batches_preserve_order(monkeypatch):
    import litellm

    sizes = []

    async def embedding(**kwargs):
        texts = kwargs["input"]
        sizes.append(len(texts))
        return SimpleNamespace(data=[{"embedding": [float(text)]} for text in texts])

    monkeypatch.setattr(litellm, "aembedding", embedding)
    service = LiteLLMEmbeddingService(model="gemini/test", dimension=1)
    vectors = await service.embed_documents([str(i) for i in range(205)])
    assert sizes == [100, 100, 5]
    assert vectors == [[float(i)] for i in range(205)]
