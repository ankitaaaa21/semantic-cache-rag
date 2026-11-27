"""Exercises the real SentenceTransformerEmbedder wrapper with a tiny, randomly
initialised model built locally (no download). Skipped if sentence-transformers
is not installed."""

import numpy as np
import pytest

st = pytest.importorskip("sentence_transformers")


def test_sentence_transformer_embedder_wrapper(tmp_path, monkeypatch):
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "how", "many", "pto", "days", "reset", "password"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    BertModel(
        BertConfig(
            vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64
        )
    ).save_pretrained(tmp_path)

    from rag_platform.embeddings import SentenceTransformerEmbedder

    emb = SentenceTransformerEmbedder(str(tmp_path))
    vecs = emb.embed(["how many pto days", "reset password"])
    assert vecs.shape == (2, emb.dimension) == (2, 32)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    assert emb.embed([]).shape == (0, 32)
