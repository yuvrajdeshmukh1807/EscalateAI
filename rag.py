"""Persistent, local cosine retrieval with reproducible indexing and stable Q&A IDs."""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import chromadb
import settings
from chromadb.config import Settings
from filelock import FileLock
from pypdf import PdfReader
from text_utils import embed


def chunks(text, size=300, overlap=40):
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be smaller than the chunk size.")
    spans = list(re.finditer(r"\S+", text))
    for start in range(0, len(spans), size - overlap):
        end = min(start + size, len(spans))
        yield text[spans[start].start() : spans[end - 1].end()]
        if end == len(spans):
            break


def pages(path):
    if path.suffix.lower() == ".pdf":
        for number, page in enumerate(PdfReader(path).pages, 1):
            yield number, page.extract_text() or ""
    else:
        yield 0, path.read_text(encoding="utf-8-sig")


@lru_cache(maxsize=4)
def _collection(state, mode):
    client = chromadb.PersistentClient(
        path=str(state / "chroma"), settings=Settings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        name=f"escalate_support_{mode}_v1",
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def collection():
    return _collection(settings.STATE, settings.embedding_mode())


@lru_cache(maxsize=1)
def _neural_model():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    return ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])


def vectors(documents):
    if settings.embedding_mode() == "minilm":
        return [v.tolist() for v in _neural_model()(list(documents))]
    return [embed(text) for text in documents]


def index_files(directory=None):
    directory = Path(directory or settings.KB)
    settings.STATE.mkdir(parents=True, exist_ok=True)
    with FileLock(str(settings.STATE / "policy-index.lock"), timeout=60):
        coll = collection()
        old = coll.get(where={"kind": "policy"}, include=["metadatas"])
        existing = dict(zip(old["ids"], old["metadatas"]))
        wanted = set()
        pending = []
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".pdf", ".txt"}:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            prefix = f"file:{path.name}:"
            unchanged = {
                i for i, m in existing.items() if i.startswith(prefix) and m.get("digest") == digest
            }
            # Re-parse changed files in full. Only skip a file after a complete upsert.
            if (
                unchanged
                and existing[next(iter(unchanged))].get("chunk_ver") == 2
                and len(unchanged) == existing[next(iter(unchanged))].get("total")
            ):
                wanted.update(unchanged)
                continue
            file_chunks = []
            for page, content in pages(path):
                blocks = (
                    [b.strip() for b in content.split("\n\n") if b.strip()]
                    if path.suffix.lower() == ".txt" and re.search(r"^Q:\s", content, re.MULTILINE)
                    else [content]
                )
                chunk_idx = 0
                for block in blocks:
                    for chunk in chunks(block):
                        key = f"{prefix}{digest}:{page}:{chunk_idx}"
                        wanted.add(key)
                        file_chunks.append(
                            (
                                key,
                                chunk,
                                {
                                    "source": path.name,
                                    "kind": "policy",
                                    "scope": "public",
                                    "page": page,
                                    "chunk": chunk_idx + 1,
                                    "digest": digest,
                                    "chunk_ver": 2,
                                },
                            )
                        )
                        chunk_idx += 1
            for _, _, metadata in file_chunks:
                metadata["total"] = len(file_chunks)
            pending.extend(file_chunks)
        for start in range(0, len(pending), 64):
            ids, docs, metas = zip(*pending[start : start + 64])
            coll.upsert(
                ids=list(ids), documents=list(docs), metadatas=list(metas), embeddings=vectors(docs)
            )
        stale = set(existing) - wanted
        if stale:
            coll.delete(ids=list(stale))
        return len(wanted)


def qa_id(question, scope="public"):
    key = hashlib.sha256(
        (scope + "\n" + " ".join(question.casefold().split())).encode()
    ).hexdigest()
    return "qa:" + key


def add_to_kb(question, answer, scope="public"):
    question, answer = question.strip(), answer.strip()
    if not question or not answer:
        raise ValueError("Enter both a question and an approved answer.")
    key = qa_id(question, scope)
    doc = f"Q: {question}\nA: {answer}"
    collection().upsert(
        ids=[key],
        documents=[doc],
        embeddings=vectors([question]),
        metadatas=[
            {
                "kind": "qa",
                "source": "human_agent",
                "scope": scope,
                "question": question,
                "answer": answer,
            }
        ],
    )
    return key


def retrieve(query, k=3, chat_id=None):
    if k <= 0 or not query.strip():
        return []
    coll = collection()
    count = coll.count()
    if not count:
        return []
    scopes = ["public", chat_id] if chat_id else ["public"]
    res = coll.query(
        query_embeddings=vectors([query]),
        n_results=min(k, count),
        where={"scope": {"$in": scopes}},
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": i, "text": d, "metadata": m, "score": round(max(-1.0, min(1.0, 1 - dist)), 4)}
        for i, d, m, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
