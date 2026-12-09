"""Load the curated contracts and build passages with original source offsets."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
Offset = tuple[int, int]
Tokenizer = Callable[[str], list[Offset]]
TOKEN = re.compile(r"\w+|[^\w\s]")
EXTRACTION_REPLACEMENTS = str.maketrans({'\uf0b7': '•', '\u00a0': ' '})


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    dataset_id: int
    title: str
    source_url: str
    start: int
    end: int
    text: str
    retrieval_text: str
    token_count: int


def load_documents(root: Path = ROOT) -> Iterator[tuple[dict, str]]:
    metadata = json.loads((root / 'data/metadata/documents.json').read_text(encoding='utf-8'))
    ids = set()
    for record in sorted(metadata, key=lambda item: item['doc_id']):
        doc_id = record['doc_id']
        if doc_id in ids or not re.fullmatch(r'nda\d{3}', doc_id):
            raise ValueError(f'Invalid or duplicate document ID: {doc_id}')
        ids.add(doc_id)
        if record['path'] != f'{doc_id}.txt':
            raise ValueError(f'{doc_id}: inventory path does not match the document ID')
        raw = (root / 'data/raw' / record['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['sha256_utf8']:
            raise ValueError(f'{doc_id}: document hash differs from the verified inventory')
        document = raw.decode('utf-8')
        if not document.strip():
            raise ValueError(f'{doc_id}: document is empty')
        yield record, document


def lexical_offsets(text: str) -> list[Offset]:
    return [match.span() for match in TOKEN.finditer(text)]


def chunk_document(
    record: dict,
    document: str,
    tokenizer: Tokenizer,
    *,
    max_tokens: int,
    overlap: int,
) -> Iterator[Chunk]:
    if not 0 <= overlap < max_tokens // 2:
        raise ValueError('Overlap must be less than half the chunk token budget')
    normalized = document.translate(EXTRACTION_REPLACEMENTS)
    offsets = tokenizer(normalized)
    if not offsets:
        raise ValueError(f'{record["doc_id"]}: no indexable text')
    start_token, index = 0, 0
    while start_token < len(offsets):
        end_token = min(start_token + max_tokens, len(offsets))
        if end_token < len(offsets):
            # Prefer a nearby clause, line or sentence boundary near the end of the window.
            earliest = max(start_token + overlap + 1, end_token - 40)
            for boundary in range(end_token, earliest - 1, -1):
                previous_end = offsets[boundary - 1][1]
                next_start = offsets[boundary][0]
                if '\n' in normalized[previous_end:next_start] or normalized[previous_end - 1] in '.;!?':
                    end_token = boundary
                    break
        start = offsets[start_token][0]
        end = offsets[end_token - 1][1]
        retrieval_text = normalized[start:end]
        yield Chunk(
            chunk_id=f'{record["doc_id"]}_chunk_{index:03d}',
            doc_id=record['doc_id'],
            dataset_id=record['dataset_id'],
            title=record['title'],
            source_url=record['url'],
            start=start,
            end=end,
            text=document[start:end],
            retrieval_text=retrieval_text,
            token_count=len(tokenizer(retrieval_text)),
        )
        if end_token == len(offsets):
            break
        start_token = end_token - overlap
        index += 1
