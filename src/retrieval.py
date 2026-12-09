"""Persistent contract-scoped search with MiniLM/Chroma or local SQLite FTS5."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory

from src.corpus import Chunk, ROOT, chunk_document, lexical_offsets, load_documents


EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
EMBEDDING_REVISION = 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
EMBEDDING_TOKEN_BUDGET = 224
LEXICAL_TOKEN_BUDGET = 180


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class SemanticIndex:
    def __init__(self, root: Path):
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError('Semantic search requires ChromaDB and Sentence Transformers.') from error
        self.client = chromadb.PersistentClient(path=str(root / 'vector_store/chroma'))
        self.model = SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device='cpu')
        if not self.model.tokenizer.is_fast:
            raise RuntimeError('MiniLM needs the fast tokenizer for character offsets.')

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self.model.tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        return [(start, end) for start, end in encoded['offset_mapping'] if end > start]

    def vectors(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def build(self, name: str, chunks: list[Chunk]) -> None:
        collection = self.client.get_or_create_collection(
            name, embedding_function=None, configuration={'hnsw': {'space': 'cosine'}}
        )
        for first in range(0, len(chunks), 64):
            batch = chunks[first:first + 64]
            collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=self.vectors([chunk.retrieval_text for chunk in batch]),
                metadatas=[{'doc_id': chunk.doc_id} for chunk in batch],
            )
        if collection.count() != len(chunks):
            raise RuntimeError('Chroma passage count differs from the processed corpus.')

    def search(self, name: str, doc_id: str, query: str, limit: int) -> list[tuple[str, float]]:
        collection = self.client.get_collection(name, embedding_function=None)
        result = collection.query(
            query_embeddings=self.vectors([query]),
            n_results=limit,
            where={'doc_id': doc_id},
            include=['distances'],
        )
        return [(chunk_id, 1.0 - distance) for chunk_id, distance in zip(result['ids'][0], result['distances'][0], strict=True)]


def snapshot_path(root: Path, backend: str) -> Path:
    if backend not in {'semantic', 'lexical'}:
        raise ValueError(f'Unknown retrieval backend: {backend}')
    return root / 'vector_store' / f'{backend}.sqlite3'


def write_json(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(contents)
            temporary.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def build_index(backend: str, root: Path = ROOT) -> dict:
    target = snapshot_path(root, backend)
    target.parent.mkdir(parents=True, exist_ok=True)
    semantic = SemanticIndex(root) if backend == 'semantic' else None
    budget = EMBEDDING_TOKEN_BUDGET if semantic else LEXICAL_TOKEN_BUDGET
    chunks, counts = [], {}
    for record, text in load_documents(root):
        passages = list(chunk_document(
            record, text, semantic.offsets if semantic else lexical_offsets, max_tokens=budget, overlap=35
        ))
        chunks.extend(passages)
        counts[record['doc_id']] = len(passages)
    if not chunks:
        raise ValueError('The inventory produced no passages.')
    token_counts = [chunk.token_count for chunk in chunks]
    if semantic and max(token_counts) + semantic.model.tokenizer.num_special_tokens_to_add() > semantic.model.max_seq_length:
        raise ValueError('A passage exceeds the MiniLM input limit after encoding.')

    payloads = [json.dumps(asdict(chunk), ensure_ascii=False, sort_keys=True) for chunk in chunks]
    export = '\n'.join(payloads) + '\n'
    settings = {'backend': backend, 'embedding_model': EMBEDDING_MODEL if semantic else None,
                'embedding_revision': EMBEDDING_REVISION if semantic else None, 'overlap': 35, 'token_budget': budget}
    digest = hashlib.sha256((json.dumps(settings, sort_keys=True) + '\n' + export).encode('utf-8')).hexdigest()
    collection = f'debaterag_{digest[:32]}' if semantic else None
    if semantic:
        semantic.build(collection, chunks)
    statistics = dict(settings, documents=len(counts), passages=len(chunks), passages_by_document=counts,
                      min_tokens=min(token_counts), max_tokens=max(token_counts),
                      mean_tokens=round(sum(token_counts) / len(token_counts), 2), fingerprint=digest)

    # Build a complete replacement snapshot before publishing it to readers.
    with TemporaryDirectory(dir=target.parent) as directory:
        database = Path(directory) / target.name
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute('CREATE TABLE metadata (collection TEXT, fingerprint TEXT)')
            conn.execute('INSERT INTO metadata VALUES (?, ?)', (collection, digest))
            conn.execute('CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, payload TEXT)')
            conn.execute('CREATE INDEX by_document ON chunks (doc_id)')
            conn.executemany('INSERT INTO chunks VALUES (?, ?, ?)', [
                (chunk.chunk_id, chunk.doc_id, payload) for chunk, payload in zip(chunks, payloads, strict=True)
            ])
            if not semantic:
                conn.execute('CREATE VIRTUAL TABLE passages USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, body)')
                conn.executemany('INSERT INTO passages VALUES (?, ?, ?)', [
                    (chunk.chunk_id, chunk.doc_id, chunk.retrieval_text) for chunk in chunks
                ])
        os.replace(database, target)

    write_json(root / 'data/processed' / f'{backend}_chunks.jsonl', export)
    write_json(root / 'data/processed' / f'{backend}_statistics.json', json.dumps(statistics, indent=2) + '\n')
    return statistics


def lexical_search(conn: sqlite3.Connection, doc_id: str, query: str, limit: int) -> list[tuple[str, float]]:
    terms = dict.fromkeys(re.findall(r'[^\W_]+', query.casefold()))
    if not terms:
        return []
    expression = ' OR '.join(f'"{term}"' for term in terms)
    candidates = conn.execute(
        'SELECT chunk_id, bm25(passages) FROM passages '
        'WHERE doc_id = ? AND passages MATCH ? ORDER BY bm25(passages), chunk_id LIMIT ?',
        (doc_id, expression, limit),
    )
    return [(chunk_id, -score) for chunk_id, score in candidates]


def search(backend: str, doc_id: str, queries: list[str], limit: int = 5, root: Path = ROOT) -> list[Hit]:
    queries = list(dict.fromkeys(query.strip() for query in queries if query.strip()))
    if not queries or limit < 1:
        raise ValueError('Supply a nonempty query and a positive result count.')
    path = snapshot_path(root, backend)
    if not path.is_file():
        raise ValueError(f'Build the {backend} index before searching.')
    with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as conn:
        rows = conn.execute('SELECT chunk_id, payload FROM chunks WHERE doc_id = ?', (doc_id,))
        scoped = dict(rows)
        if not scoped:
            raise ValueError(f'Unknown contract: {doc_id}')

        limit = min(limit, len(scoped))
        (collection,) = conn.execute('SELECT collection FROM metadata').fetchone()
        semantic = SemanticIndex(root) if collection else None
        scores = defaultdict(float)
        for query in queries:
            results = (semantic.search(collection, doc_id, query, limit) if semantic
                       else lexical_search(conn, doc_id, query, limit))
            for rank, (chunk_id, score) in enumerate(results, 1):
                if chunk_id not in scoped:
                    raise RuntimeError('Search returned a passage outside the selected contract.')
                scores[chunk_id] += score if len(queries) == 1 else 1 / (60 + rank)
        ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:limit]
        return [Hit(Chunk(**json.loads(scoped[chunk_id])), scores[chunk_id]) for chunk_id in ordered]
