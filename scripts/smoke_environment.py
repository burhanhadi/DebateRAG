"""Verify Phase 1 and Phase 2 setup, retrieval, and structured inference."""

import argparse
from importlib import metadata
from pathlib import Path
import sys
from typing import TypedDict


ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from scripts.validate_dataset import run
from src.corpus import load_documents
from src.inference import probe_openrouter
from src.retrieval import build_index, search


def check_dataset() -> None:
    archive = ROOT / 'contract-nli.zip'
    if not archive.is_file():
        documents = list(load_documents())
        annotations = sum(sum(record['original_label_counts'].values()) for record, _ in documents)
        if len(documents) != 40 or annotations != 680:
            raise RuntimeError('The restored corpus or inventory is incomplete.')
        print('Verified restored text hashes and inventory. Source archive is currently absent.')
        return
    report = run(archive, write=False)
    if (report['subset_contracts'] != 40 or report['matching_restored_text_files'] != 40
            or not report['matching_restored_metadata']):
        raise RuntimeError('Restore and verify all 40 contracts with scripts/validate_dataset.py --write.')
    if sum(report['original_label_counts'].values()) != 680:
        raise RuntimeError('The ContractNLI subset has an unexpected annotation count.')


def check_graph() -> None:
    from langgraph.graph import END, START, StateGraph

    class State(TypedDict):
        count: int

    def increment(state: State) -> State:
        return {'count': state['count'] + 1}

    graph = StateGraph(State)
    graph.add_node('increment', increment)
    graph.add_edge(START, 'increment')
    graph.add_edge('increment', END)
    if graph.compile().invoke({'count': 0}) != {'count': 1}:
        raise RuntimeError('LangGraph returned an unexpected state')


def check_index(backend: str) -> None:
    statistics = build_index(backend)
    if statistics['documents'] != 40:
        raise RuntimeError(f'{backend} index did not cover all 40 contracts.')
    for doc_id in ('nda004', 'nda015'):
        hits = search(backend, doc_id, ['obligations of the receiving party', 'confidential information'], limit=3)
        if not hits or any(hit.chunk.doc_id != doc_id for hit in hits):
            raise RuntimeError(f'{backend} search did not return scoped results for {doc_id}.')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Verify dataset integrity and SQLite retrieval.')
    args = parser.parse_args()
    print(f'Python {sys.version.split()[0]}')
    checks = [('ContractNLI integrity', check_dataset), ('SQLite document-scoped retrieval', lambda: check_index('lexical'))]
    if not args.offline:
        for package in ('langgraph', 'chromadb', 'sentence-transformers'):
            try:
                print(f'{package} {metadata.version(package)}')
            except metadata.PackageNotFoundError:
                print(f'{package} is missing')
        checks.extend([
            ('LangGraph state transition', check_graph),
            ('MiniLM/Chroma full-corpus retrieval', lambda: check_index('semantic')),
            ('OpenRouter structured inference', probe_openrouter),
        ])
    failures = 0
    for name, check in checks:
        try:
            check()
        except Exception as error:
            failures += 1
            print(f'FAIL {name}: {error}', file=sys.stderr)
        else:
            print(f'PASS {name}')
    if args.offline:
        print('Skipped LangGraph, the semantic index and the live OpenRouter probe.')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
