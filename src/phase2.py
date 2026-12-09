"""Build, inspect and query the Phase 2 retrieval pipeline."""

import argparse
from dataclasses import asdict
import json
import sqlite3

from src.inference import answer_question, openrouter_model, probe_openrouter
from src.retrieval import build_index, search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build', help='Build a persistent index and export its passages.')
    lookup = commands.add_parser('search', help='Inspect passages scoped to the selected contract.')
    ask = commands.add_parser('ask', help='Generate a cited preview answer from the selected contract.')
    commands.add_parser('probe', help='Test OpenRouter with a synthetic structured request.')
    for command in (build, lookup, ask):
        command.add_argument('--backend', choices=('semantic', 'lexical'), default='lexical')
    for command in (lookup, ask):
        command.add_argument('doc_id')
        command.add_argument('query')
        command.add_argument('--query', action='append', default=[], dest='additional_queries')
        command.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    try:
        if args.command == 'build':
            result = build_index(args.backend)
        elif args.command == 'probe':
            model = probe_openrouter()
            result = {'provider': 'openrouter', 'model': openrouter_model(), 'reported_model': model,
                      'completion_received': True}
        else:
            hits = search(args.backend, args.doc_id, [args.query, *args.additional_queries], args.top_k)
            result = {'doc_id': args.doc_id, 'backend': args.backend, 'evidence': [asdict(hit) for hit in hits]}
            if args.command == 'ask':
                result['provider'] = 'openrouter'
                result['model'] = openrouter_model()
                result['response'] = answer_question(args.query, hits)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f'DebateRAG: {error}\n')


if __name__ == '__main__':
    main()
