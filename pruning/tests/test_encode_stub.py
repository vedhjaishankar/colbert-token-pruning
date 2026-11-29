"""Checks the PyLate adapter's mask/alignment logic with a stub model (no download)."""
import numpy as np

from apvp.encode import PyLateEncoder, cached_encode_docs


class _StubModel:
    def encode(self, texts, is_query, output_value="token_embeddings", **kw):
        if is_query:
            return [np.ones((32, 4), dtype=np.float32) for _ in texts]
        embs, ids, masks = [], [], []
        for j, _ in enumerate(texts):
            L = 6
            embs.append(np.arange(L * 4, dtype=np.float32).reshape(L, 4) + j)
            ids.append(np.array([101, 2, 50 + j, 1012, 60, 0]))  # [CLS] [D] tok punct tok [PAD]
            masks.append(np.array([1, 1, 1, 0, 1, 0], dtype=bool))
        assert output_value is None
        return {"token_embeddings": embs, "input_ids": ids, "attention_mask": masks, "masks": masks}


def test_pylate_adapter_alignment(tmp_path):
    enc = PyLateEncoder.__new__(PyLateEncoder)
    enc.model, enc.batch_size, enc.name = _StubModel(), 8, "stub"
    out = enc.encode_docs(["a", "b"])
    assert [len(e) for e in out.embs] == [4, 4]
    assert out.token_ids[1].tolist() == [101, 2, 51, 60]
    np.testing.assert_array_equal(out.embs[0][3], np.arange(16, 20, dtype=np.float32))
    assert enc.encode_queries(["q1", "q2"]).shape == (2, 32, 4)
    cached = cached_encode_docs(enc, ["a", "b"], str(tmp_path))  # writes + reloads cache
    assert [t.tolist() for t in cached.token_ids] == [t.tolist() for t in out.token_ids]
