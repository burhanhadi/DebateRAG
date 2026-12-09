"""Run all three architectures against one frozen benchmark with durable records."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from random import Random
import sqlite3
import sys
from time import perf_counter

from src.benchmark import load_benchmark
from src.corpus import ROOT, load_documents
from src.evaluate import METHODS, verify
from src.inference import openrouter_model, track_usage
from src.retrieval import snapshot_path
from src.verification import build_debate_graph


ORDER_SEED = 56


def digest(path: Path) -> str:
    with path.open('rb') as file:
        return sha256(file.read()).hexdigest()


@contextmanager
def run_lock(directory: Path, filename: str):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / filename).open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another process already owns {directory / filename}.') from None
        yield


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open('a+b') as file:
        file.seek(0)
        content = file.read()
        # An interrupted writer can leave an unterminated final row. Keep completed lines.
        complete = content[:content.rfind(b'\n') + 1]
        if complete != content:
            file.truncate(len(complete))
    return [json.loads(line) for line in complete.splitlines() if line]


def append_record(file, row: dict) -> None:
    file.write(json.dumps(row, ensure_ascii=False) + '\n')
    file.flush()
    os.fsync(file.fileno())


def latest_predictions(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row['method'], row['claim_id']): row for row in rows}


def frozen_manifest(split: str, cases: list[dict], backend: str, top_k: int, rounds: int) -> dict:
    sources = ('benchmark.py', 'corpus.py', 'evaluate.py', 'experiments.py', 'inference.py', 'retrieval.py', 'verification.py')
    return {
        'protocol': 1, 'split': split, 'claim_ids': [case['claim_id'] for case in cases],
        'architectures': list(METHODS), 'model': openrouter_model(), 'backend': backend, 'top_k': top_k,
        'rounds': rounds, 'order_seed': ORDER_SEED, 'langgraph': version('langgraph'),
        'python': sys.version.split()[0], 'index_sha256': digest(snapshot_path(ROOT, backend)),
        'benchmark_sha256': digest(ROOT / 'data/benchmark' / f'{split}.json'),
        'source_sha256': {name: digest(ROOT / 'src' / name) for name in sources},
    }


def run_prediction(method: str, case: dict, title: str, config: dict, graph) -> dict:
    started = perf_counter()
    with track_usage() as events:
        try:
            result = verify(method, case['target_doc_id'], title, case['claim'], config['backend'],
                            config['top_k'], config['rounds'], graph=graph)
            result['execution_status'] = 'ok'
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            result = {'execution_status': 'failed', 'error': str(error), 'claim': case['claim'],
                      'target_doc_id': case['target_doc_id'], 'method': method, 'model': config['model'],
                      'latency_seconds': round(perf_counter() - started, 4)}
    return {**result, 'claim_id': case['claim_id'], 'usage': events,
            'recorded_at_utc': datetime.now(timezone.utc).isoformat()}


def run_experiment(args) -> dict:
    splits, _ = load_benchmark()
    cases = splits[args.split][:args.limit]
    titles = {record['doc_id']: record['title'] for record, _ in load_documents()}
    graph = build_debate_graph()
    config = frozen_manifest(args.split, cases, args.backend, args.top_k, args.rounds)
    jobs = [(method, case) for case in cases for method in METHODS]
    Random(ORDER_SEED).shuffle(jobs)

    with run_lock(args.output, '.prediction.lock'):
        manifest = args.output / 'config.json'
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != config:
                raise ValueError('This output directory belongs to a different frozen configuration.')
        else:
            manifest.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        path = args.output / 'predictions.jsonl'
        existing = latest_predictions(records(path))
        pending = [(method, case) for method, case in jobs
                   if existing.get((method, case['claim_id']), {}).get('execution_status') != 'ok']
        with path.open('a', encoding='utf-8') as output, ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run_prediction, method, case, titles[case['target_doc_id']], config, graph)
                       for method, case in pending]
            for completed, future in enumerate(as_completed(futures), 1):
                row = future.result()
                append_record(output, row)
                existing[(row['method'], row['claim_id'])] = row
                if row['execution_status'] == 'failed':
                    print(f"{row['method']} {row['claim_id']}: {row['error']}", file=sys.stderr, flush=True)
                if completed % 10 == 0 or completed == len(pending):
                    print(f'Predictions recorded: {len(jobs) - len(pending) + completed}/{len(jobs)}',
                          file=sys.stderr, flush=True)
    failures = sum(existing.get((method, case['claim_id']), {}).get('execution_status') != 'ok'
                   for method, case in jobs)
    return {'expected': len(jobs), 'completed': len(jobs) - failures, 'failures': failures,
            'predictions': str(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--split', choices=('development', 'test'), default='test')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--backend', choices=('lexical', 'semantic'), default='lexical')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--rounds', type=int, choices=(1, 2), default=1)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if min(args.top_k, args.workers, args.limit if args.limit is not None else 1) < 1:
        parser.error('Top-k, workers and any limit must be positive.')
    try:
        result = run_experiment(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'DebateRAG: {error}\n')
    print(json.dumps(result, indent=2))
    return int(bool(result['failures']))


if __name__ == '__main__':
    raise SystemExit(main())
