"""Tests for update_chunk_metadata in src/rag/vector_store_management.py.

Uses a local Chroma store with a fake embedding function, so no API calls are made.

Run with pytest or directly:
    python tests/test_metadata_update.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from src.rag.vector_store_management import update_chunk_metadata

SOURCE_A = "uploads/a.pdf"
SOURCE_B = "uploads/b.pdf"


class CountingEmbeddings:
    """Deterministic fake embeddings that count how often documents are embedded."""

    def __init__(self):
        self.document_calls = 0

    def _vector(self, text):
        return [float(len(text)), float(sum(map(ord, text)) % 97), 1.0]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def base_metadata(source, title):
    return {
        "source": source,
        "title": title,
        "valid_from": 15000101,
        "valid_to": 99991231,
        "downloadable": False,
        "doc_class": 3,
        "edited_by": "system",
        "page_number": 1,
    }


def make_store(directory):
    embeddings = CountingEmbeddings()
    store = Chroma(persist_directory=directory, embedding_function=embeddings, collection_name="test")
    docs = [
        Document(page_content=f"chunk {i} of {source}", metadata=base_metadata(source, title))
        for source, title in ((SOURCE_A, "A"), (SOURCE_B, "B"))
        for i in range(3)
    ]
    store.add_documents(docs, ids=[f"id{i}" for i in range(len(docs))])
    return store, embeddings


def chunks_by_source(store):
    data = store._collection.get(include=["metadatas", "embeddings"])
    result = {}
    for chunk_id, meta, emb in zip(data["ids"], data["metadatas"], data["embeddings"]):
        result.setdefault(meta["source"], {})[chunk_id] = (meta, list(emb))
    return result


def test_updates_only_metadata_of_selected_source():
    with tempfile.TemporaryDirectory() as tmp:
        store, embeddings = make_store(tmp)
        before = chunks_by_source(store)
        calls_before = embeddings.document_calls

        doc_list = {
            SOURCE_A: {"title": "A neu", "valid_from": 20240101, "valid_to": 20251231,
                       "downloadable": True, "doc_class": 1, "edited_by": "Tester", "date_edited": 20261214},
            SOURCE_B: {"title": "B neu", "doc_class": 2},  # not selected -> must stay unchanged
        }
        result = update_chunk_metadata(store, doc_list, sources=[SOURCE_A])

        assert result == {"updated_chunks": 3, "missing_sources": [], "success": True}
        assert embeddings.document_calls == calls_before, "metadata update must not embed"

        after = chunks_by_source(store)
        for chunk_id, (meta, emb) in after[SOURCE_A].items():
            assert meta["title"] == "A neu"
            assert meta["valid_from"] == 20240101 and meta["valid_to"] == 20251231
            assert meta["downloadable"] is True and meta["doc_class"] == 1
            assert meta["edited_by"] == "Tester" and meta["date_edited"] == 20261214
            assert meta["page_number"] == 1  # untouched fields are kept
            assert emb == before[SOURCE_A][chunk_id][1], "embedding must be unchanged"
        assert after[SOURCE_B] == before[SOURCE_B]

        # second run: nothing left to update
        again = update_chunk_metadata(store, doc_list, sources=[SOURCE_A])
        assert again["updated_chunks"] == 0


def test_full_sync_and_missing_sources():
    with tempfile.TemporaryDirectory() as tmp:
        store, embeddings = make_store(tmp)
        calls_before = embeddings.document_calls
        doc_list = {
            SOURCE_A: {"title": "A"},  # already in sync
            SOURCE_B: {"title": "B neu"},
            "uploads/missing.pdf": {"title": "fehlt"},
        }
        result = update_chunk_metadata(store, doc_list)
        assert result["updated_chunks"] == 3
        assert result["missing_sources"] == ["uploads/missing.pdf"]
        assert embeddings.document_calls == calls_before
        assert all(meta["title"] == "B neu" for meta, _ in chunks_by_source(store)[SOURCE_B].values())


def test_unknown_source_is_ignored():
    with tempfile.TemporaryDirectory() as tmp:
        store, _ = make_store(tmp)
        result = update_chunk_metadata(store, {SOURCE_A: {"title": "x"}}, sources=["not/in/doc_list.pdf"])
        assert result == {"updated_chunks": 0, "missing_sources": [], "success": True}


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
