import pytest

from app.rag.documents import chunk_text, load_kb, tokenize
from app.rag.retriever import StageFlags, rrf_combine


def test_tokenize_keeps_decimals():
    assert "1.5" in tokenize("stop a 1.5×ATR")
    assert "70" in tokenize("RSI 70")


def test_chunking_overlap():
    text = " ".join(chr(97 + i // 26) + chr(97 + i % 26) for i in range(500))
    chunks = chunk_text(text, max_tokens=200, overlap=60)
    assert len(chunks) == 4
    assert chunks[0].split()[-60:] == chunks[1].split()[:60]


def test_chunking_invalid_params():
    with pytest.raises(ValueError):
        chunk_text("hola", 10, 10)


def test_kb_has_metadata(config):
    docs = load_kb(config.resolve(config.rag.kb_dir))
    assert len(docs) >= 6
    assert all(d.source and d.date and d.content_type for d in docs)


def test_rrf_prefers_items_in_both_lists():
    fused = rrf_combine(["a", "b", "c"], ["c", "a", "d"])
    assert fused[0] == "a" and fused[1] == "c"


@pytest.mark.parametrize("flags", [StageFlags(True, False, False), StageFlags(False, True, False),
                                   StageFlags(True, True, False), StageFlags(True, True, True)])
def test_four_configurations(retriever, flags):
    res = retriever.retrieve("¿qué significa RSI 70 sobrecompra?", flags=flags)
    assert 1 <= len(res) <= retriever.cfg.top_final
    assert res[0].doc_id == "rsi", flags.name


def test_bm25_exact_numeric_term(retriever):
    res = retriever.retrieve("stop 1.5 ATR", flags=StageFlags(True, False, False))
    assert res[0].doc_id == "atr_stops"


def test_per_doc_cap(retriever):
    res = retriever.retrieve("RSI", top_k=10, flags=StageFlags(True, True, False))
    from collections import Counter

    assert max(Counter(c.doc_id for c in res).values()) <= retriever.cfg.per_doc_cap


def test_chunks_carry_metadata(retriever):
    c = retriever.retrieve("halving abril 2024")[0]
    assert c.doc_id == "halvings" and c.date and c.source and "::" in c.id


def test_min_rerank_score_filters_irrelevant(retriever):
    from app.rag.retriever import HybridRetriever

    strict = HybridRetriever(list(retriever.chunks.values()), retriever.cfg.model_copy(update={"min_rerank_score": 2.0}),
                             vector=retriever.vector, reranker=retriever.reranker)
    relevant = strict.retrieve("RSI 70 sobrecompra")
    assert relevant and all(c.score >= 2.0 for c in relevant)
    assert strict.retrieve("receta de empanadas salteñas") == []


def test_kb_has_multichunk_documents(retriever):
    from collections import Counter

    per_doc = Counter(c.doc_id for c in retriever.chunks.values())
    assert len(per_doc) >= 18 and max(per_doc.values()) >= 2
