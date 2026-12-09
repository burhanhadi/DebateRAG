"""Compare DebateRAG with a single-agent prompt given its exact retrieved passages."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

from src.audit import frozen_inputs
from src.corpus import Chunk, load_documents
from src.experiments import append_record, digest, records, run_lock
from src.inference import openrouter_model, track_usage
from src.metrics import divide, usage_total
from src.retrieval import Hit
from src.verification import baseline


def evidence_matched(case: dict, debate: dict, title: str, config: dict, *, run=baseline) -> dict:
    hits = [Hit(Chunk(**item['chunk']), item['score']) for item in debate['evidence']]
    row = {'claim_id': case['claim_id'], 'target_doc_id': case['target_doc_id'],
           'passage_ids': [hit.chunk.chunk_id for hit in hits]}
    with track_usage() as events:
        try:
            result = run('rag', case['claim'], case['target_doc_id'], title, config['backend'], config['top_k'],
                         retrieve=lambda *_: hits)
            if [item['chunk']['chunk_id'] for item in result['evidence']] != row['passage_ids']:
                raise RuntimeError('Evidence-matched run changed the passage sequence.')
            row.update(execution_status='ok', result=result['result'])
        except (OSError, RuntimeError, ValueError) as error:
            row.update(execution_status='failed', error=str(error))
    return {**row, 'usage': events}


def run_ablation(directory: Path, workers: int) -> dict:
    config, cases, predictions = frozen_inputs(directory)
    if config['model'] != openrouter_model():
        raise ValueError('Use the same model as the primary run for this ablation.')
    if any(predictions.get(('debate', case['claim_id']), {}).get('execution_status') != 'ok' for case in cases):
        raise ValueError('Evidence-matched comparison requires one successful debate prediction for every selected case.')
    titles = {record['doc_id']: record['title'] for record, _ in load_documents()}
    inputs = {'predictions_sha256': digest(directory / 'predictions.jsonl'), 'model': config['model'],
              'script_sha256': digest(Path(__file__)), 'purpose': 'exploratory evidence-matched comparison'}
    with run_lock(directory, '.ablation.lock'):
        manifest = directory / 'evidence-matched-config.json'
        if manifest.exists() and json.loads(manifest.read_bytes()) != inputs:
            raise ValueError('The evidence-matched inputs changed.')
        manifest.write_text(json.dumps(inputs, indent=2) + '\n', encoding='utf-8')
        path = directory / 'evidence-matched-predictions.jsonl'
        latest = {row['claim_id']: row for row in records(path)}
        pending = [case for case in cases if latest.get(case['claim_id'], {}).get('execution_status') != 'ok']
        with path.open('a', encoding='utf-8') as output, ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(evidence_matched, case, predictions[('debate', case['claim_id'])],
                                   titles[case['target_doc_id']], config) for case in pending]
            for completed, future in enumerate(as_completed(futures), 1):
                row = future.result()
                append_record(output, row)
                latest[row['claim_id']] = row
                if completed % 10 == 0 or completed == len(pending):
                    print(f'Evidence-matched predictions recorded: {len(cases)-len(pending)+completed}/{len(cases)}',
                          file=sys.stderr, flush=True)
        debate_only, matched_only, debate_correct, matched_correct, failures = 0, 0, 0, 0, 0
        for case in cases:
            claim_id, truth = case['claim_id'], case['gold_verdict']
            a = predictions[('debate', claim_id)]['result']['verdict'] == truth
            b = latest.get(claim_id, {}).get('result', {}).get('verdict') == truth
            debate_only += a and not b
            matched_only += b and not a
            debate_correct += a
            matched_correct += b
            failures += latest.get(claim_id, {}).get('execution_status') != 'ok'
        costs = [usage_total(row['usage'], 'cost_usd', row['execution_status'] == 'ok') for row in records(path)]
        result = {'claims': len(cases), 'matched_failures': failures, 'debate_only_correct': debate_only,
                  'matched_only_correct': matched_only, 'debate_correct': debate_correct,
                  'matched_rag_correct': matched_correct, 'debate_accuracy': divide(debate_correct, len(cases)),
                  'matched_rag_accuracy': divide(matched_correct, len(cases)),
                  'cost_usd': round(sum(cost for cost in costs if cost is not None), 8)}
        (directory / 'evidence-matched-metrics.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Workers must be positive.')
    try:
        result = run_ablation(args.run, args.workers)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'DebateRAG: {error}\n')
    print(json.dumps(result, indent=2))
    return int(bool(result['matched_failures']))


if __name__ == '__main__':
    raise SystemExit(main())
