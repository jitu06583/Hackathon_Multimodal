"""RAG pipeline: Chroma vector store + HuggingFace sentence-transformers embeddings."""

from __future__ import annotations
import json
import os
from typing import List, Dict, Any, Optional

from config import config
from schemas import RAGMatch


# ---------------------------------------------------------------------------
# Embedding helper (sentence-transformers, no API key needed)
# ---------------------------------------------------------------------------

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        model_name = "google/siglip2-base-patch16-224"
        print(f"Loading embedding model: {model_name}...")
        _embedder = SentenceTransformer(model_name)
    return _embedder


def embed_texts(texts: List[str]) -> List[List[float]]:
    embedder = get_embedder()
    return embedder.encode(texts, show_progress_bar=False).tolist()


# ---------------------------------------------------------------------------
# Chroma collection
# ---------------------------------------------------------------------------

_collection = None
_COLLECTION_NAME = "design_references"


def get_collection():
    global _collection
    if _collection is not None:
        return _collection

    import chromadb
    from chromadb.config import Settings

    os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)

    try:
        _collection = client.get_collection(_COLLECTION_NAME)
    except Exception:
        _collection = client.create_collection(
            _COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    return _collection


# ---------------------------------------------------------------------------
# Index seeding
# ---------------------------------------------------------------------------

def _build_doc_text(design: Dict[str, Any]) -> str:
    """Combine metadata fields into a searchable text string."""
    parts = [
        design.get("title", ""),
        design.get("category", ""),
        design.get("description", ""),
        " ".join(design.get("tags", [])),
        design.get("platform", ""),
        design.get("style", ""),
    ]
    return " | ".join(p for p in parts if p)


def seed_reference_index(force: bool = False) -> int:
    """Load reference_designs.json into Chroma. Returns number of docs indexed."""
    collection = get_collection()

    if not force and collection.count() > 0:
        return collection.count()
    print("Seeding reference design index from sample data...")
    print(f"Current count: {collection.count()}. Force reindex: {force}")
    print(f"Loading data from: {config.SAMPLE_DATA_PATH}")
    if not os.path.exists(config.SAMPLE_DATA_PATH):
        print(f"Sample data file not found: {config.SAMPLE_DATA_PATH}")
        return 0

    with open(config.SAMPLE_DATA_PATH, "r", encoding="utf-8") as f:
        print(f"Reading sample data from: {config.SAMPLE_DATA_PATH}")
        designs = json.load(f)

    ids = [str(d["id"]) for d in designs]
    texts = [_build_doc_text(d) for d in designs]
    embeddings = embed_texts(texts)
    metadatas = [
        {
            "title": d.get("title", ""),
            "category": d.get("category", ""),
            "platform": d.get("platform", ""),
            "style": d.get("style", ""),
            "url": d.get("url", ""),
            "description": d.get("description", "")[:500],
        }
        for d in designs
    ]

    # Upsert in batches
    batch_size = 50
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )

    return collection.count()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_similar_designs(
    query: str,
    n_results: int = 5,
    category_filter: Optional[str] = None,
) -> List[RAGMatch]:
    """Return top-n similar reference designs for the given query."""
    collection = get_collection()

    if collection.count() == 0:
        seed_reference_index()

    if collection.count() == 0:
        return []

    query_embedding = embed_texts([query])[0]

    where_filter = {"category": category_filter} if category_filter else None

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count()),
            where=where_filter,
            include=["metadatas", "distances", "documents"],
        )
    except Exception:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n_results, collection.count()),
            include=["metadatas", "distances", "documents"],
        )

    matches = []
    for i, meta in enumerate(results["metadatas"][0]):
        distance = results["distances"][0][i]
        similarity = round(1 - distance, 3)
        matches.append(
            RAGMatch(
                title=meta.get("title", "Unknown"),
                category=meta.get("category", ""),
                similarity_score=max(0.0, similarity),
                rationale=meta.get("description", "Similar design pattern found in reference library."),
                url=meta.get("url") or None,
            )
        )

    return sorted(matches, key=lambda m: m.similarity_score, reverse=True)


def get_index_status() -> Dict[str, Any]:
    """Return current state of the Chroma index."""
    try:
        collection = get_collection()
        count = collection.count()
        return {"indexed": count > 0, "count": count, "error": None}
    except Exception as e:
        return {"indexed": False, "count": 0, "error": str(e)}
