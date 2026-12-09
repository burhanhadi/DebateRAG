"""Validate the benchmark, run OpenRouter verification, or display the debate graph."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from src.benchmark import load_benchmark
from src.corpus import ROOT
from src.inference import openrouter_model
from src.verification import baseline, build_debate_graph


METHODS = ('zero-shot', 'rag', 'debate')


def verify(
    method: str, doc_id: str, title: str, claim: str, backend: str, top_k: int, rounds: int,
    *, graph=None,
) -> dict:
    if top_k < 1 or not claim.strip() or rounds not in (1, 2):
        raise ValueError('Supply a nonempty claim, positive top-k and one or two debate rounds.')
    started = perf_counter()
    if method == 'debate':
        graph = graph if graph is not None else build_debate_graph()
        state = graph.invoke({'claim': claim, 'doc_id': doc_id, 'title': title,
                              'backend': backend, 'top_k': top_k, 'max_rounds': rounds},
                             config={'recursion_limit': 12})
        output = {'result': state['result'], 'evidence': [asdict(hit) for hit in state['evidence']],
                  'queries': state['queries'], 'debate_history': state['history'], 'rounds_run': state['round_count']}
    else:
        output = baseline(method, claim, doc_id, title, backend, top_k)
    return {**output, 'claim': claim, 'target_doc_id': doc_id, 'method': method, 'model': openrouter_model(),
            'backend': backend if method != 'zero-shot' else None, 'top_k': top_k if method != 'zero-shot' else None,
            'latency_seconds': round(perf_counter() - started, 4)}


def run_benchmark(args, titles: dict[str, str], cases: list[dict]) -> dict:
    selected = cases[:args.limit] if args.limit is not None else cases
    model = openrouter_model()
    graph = build_debate_graph() if args.method == 'debate' else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open('x', encoding='utf-8') as output:
        for case in selected:
            doc_id = case['target_doc_id']
            try:
                row = verify(args.method, doc_id, titles[doc_id], case['claim'], args.backend, args.top_k,
                             args.rounds, graph=graph)
                row['execution_status'] = 'ok'
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
                failures += 1
                row = {'execution_status': 'failed', 'error': str(error), 'method': args.method,
                       'target_doc_id': doc_id, 'model': model}
            row['claim_id'] = case['claim_id']
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
            output.flush()
    return {'attempted': len(selected), 'failures': failures, 'predictions': str(args.output)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('validate', help='Verify benchmark labels, evidence and split separation.')
    commands.add_parser('graph', help='Print the compiled debate graph in Mermaid format.')
    single = commands.add_parser('verify', help='Verify one contract claim.')
    single.add_argument('doc_id')
    single.add_argument('claim')
    run = commands.add_parser('run', help='Run a benchmark split and save JSONL predictions.')
    run.add_argument('--split', choices=('development', 'test'), default='development')
    run.add_argument('--limit', type=int)
    run.add_argument('--output', type=Path, required=True)
    for command in (single, run):
        command.add_argument('--method', choices=METHODS, required=True)
        command.add_argument('--backend', choices=('lexical', 'semantic'), default='lexical')
        command.add_argument('--top-k', type=int, default=5)
        command.add_argument('--rounds', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        if args.command == 'graph':
            print(build_debate_graph().get_graph().draw_mermaid())
            return 0
        if args.command == 'validate':
            _, result = load_benchmark()
        else:
            inventory = json.loads((ROOT / 'data/metadata/documents.json').read_bytes())
            titles = {record['doc_id']: record['title'] for record in inventory}
            if args.command == 'verify':
                if args.doc_id not in titles:
                    raise ValueError(f'Unknown contract: {args.doc_id}')
                result = verify(args.method, args.doc_id, titles[args.doc_id], args.claim,
                                args.backend, args.top_k, args.rounds)
            else:
                if args.top_k < 1 or (args.limit is not None and args.limit < 1):
                    raise ValueError('Top-k and benchmark limit must be positive.')
                splits, _ = load_benchmark()
                result = run_benchmark(args, titles, splits[args.split])
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(bool(result.get('failures')))
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'DebateRAG: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
