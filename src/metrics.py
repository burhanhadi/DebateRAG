"""Compute claim-level grounding metrics and paired benchmark comparisons."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean, median

from src.benchmark import VERDICTS
from src.evaluate import METHODS


FAILURE = 'EXECUTION_FAILURE'
REFUSAL = 'INSUFFICIENT_INFORMATION'


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def covered_spans(spans: list[dict], chunks: list[dict]) -> int:
    intervals = sorted((chunk['start'], chunk['end']) for chunk in chunks)
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum(any(start <= span['start'] and end >= span['end'] for start, end in merged) for span in spans)


def evaluation_row(case: dict, method: str, prediction: dict, assessment: dict | None) -> dict:
    succeeded = prediction.get('execution_status') == 'ok'
    result = prediction['result'] if succeeded else {}
    verdict = result.get('verdict', FAILURE)
    if verdict not in (*VERDICTS, FAILURE) or (succeeded and verdict == FAILURE):
        raise ValueError(f'Invalid verdict for {method} {case["claim_id"]}.')
    doc_id = case['target_doc_id']
    chunks = [item['chunk'] for item in prediction.get('evidence', [])]
    scoped = {chunk['chunk_id']: chunk for chunk in chunks if chunk['doc_id'] == doc_id}
    citations = result.get('citations', [])
    gold = case['gold_evidence']
    coverage_eligible = succeeded and method != 'zero-shot' and bool(gold)
    coverage = covered_spans(gold, list(scoped.values())) if coverage_eligible else None
    discussion = prediction.get('debate_history', [])
    argument_ids = {reference for turn in discussion for side in ('pro', 'con')
                    for reference in turn[side]['citations']}
    cited = [scoped[value] for value in citations if value in scoped]
    argument_covers = covered_spans(gold, [scoped[value] for value in argument_ids if value in scoped])
    usage = prediction.get('usage', [])
    status = 'ok' if succeeded else prediction.get('execution_status', 'missing')
    if succeeded and prediction['target_doc_id'] != doc_id:
        raise ValueError(f'Incorrect target contract for {method} {case["claim_id"]}.')
    correct = verdict == case['gold_verdict']

    if correct:
        error = None
    elif not succeeded:
        error = 'execution_failure'
    elif method == 'zero-shot':
        error = 'zero_shot_verdict_disagreement'
    elif coverage_eligible and coverage < len(gold) and (not assessment or assessment['retrieval_sufficiency'] == 'missing'):
        error = 'retrieval_coverage_gap'
    elif method == 'debate' and gold and coverage == len(gold) and argument_covers < len(gold):
        error = 'debate_did_not_cite_all_retrieved_gold'
    elif method == 'debate':
        error = 'judge_verdict_disagreement'
    else:
        error = 'rag_verdict_disagreement'

    return {
        'claim_id': case['claim_id'], 'doc_id': doc_id, 'method': method,
        'gold': case['gold_verdict'], 'prediction': verdict, 'correct': correct, 'status': status,
        'error_category': error, 'scope_violations': sum(chunk['doc_id'] != doc_id for chunk in chunks),
        'gold_spans': len(gold) if coverage_eligible else None, 'retrieved_gold_spans': coverage,
        'cited_gold_spans': covered_spans(gold, cited) if coverage_eligible else None,
        'citation_count': len(citations), 'valid_citations': len(cited),
        'citation_faithfulness': assessment['citation_faithfulness'] if assessment else None,
        'audit_retrieval_sufficiency': assessment['retrieval_sufficiency'] if assessment else None,
        'assertions': len(assessment['assertions']) if assessment else None,
        'unsupported_assertions': sum(not item['supported'] for item in assessment['assertions']) if assessment else None,
        'latency_seconds': prediction.get('latency_seconds'), 'provider_completions': len(usage),
        'prompt_tokens': usage_total(usage, 'prompt_tokens', succeeded),
        'completion_tokens': usage_total(usage, 'completion_tokens', succeeded),
        'total_tokens': usage_total(usage, 'total_tokens', succeeded),
        'cost_usd': usage_total(usage, 'cost_usd', succeeded),
    }


def usage_total(events: list[dict], key: str, succeeded: bool = True):
    values = [event.get(key) for event in events]
    if (values or succeeded) and all(type(value) in (int, float) and value >= 0 for value in values):
        return sum(values)
    return None


def values(rows: list[dict], key: str) -> list:
    return [row[key] for row in rows if row[key] is not None]


def classification(rows: list[dict]) -> tuple[dict, dict]:
    confusion = {truth: {pred: 0 for pred in (*VERDICTS, FAILURE)} for truth in VERDICTS}
    for row in rows:
        confusion[row['gold']][row['prediction']] += 1
    per_class = {}
    for label, counts in confusion.items():
        true_positives = counts[label]
        predicted = sum(record[label] for record in confusion.values())
        support = sum(counts.values())
        per_class[label] = {'support': support, 'predicted': predicted, 'true_positives': true_positives,
                            'precision': divide(true_positives, predicted), 'recall': divide(true_positives, support),
                            'f1': divide(2 * true_positives, predicted + support)}
    return per_class, confusion


def method_metrics(rows: list[dict]) -> dict:
    per_class, confusion = classification(rows)
    succeeded = [row for row in rows if row['status'] == 'ok']
    conditional = [row for row in rows if row['gold'] == 'CONDITIONAL']
    faithfulness = Counter(row['citation_faithfulness'] for row in rows)
    latencies = values(succeeded, 'latency_seconds')
    tokens = values(succeeded, 'total_tokens')
    costs = values(rows, 'cost_usd')
    return {
        'claims': len(rows), 'completed': len(succeeded), 'correct': sum(row['correct'] for row in rows),
        'accuracy': divide(sum(row['correct'] for row in rows), len(rows)),
        'macro_f1': mean(metrics['f1'] or 0 for metrics in per_class.values()),
        'conditional_accuracy': divide(sum(row['correct'] for row in conditional), len(conditional)),
        'class_metrics': per_class, 'confusion': confusion, 'refusal': per_class[REFUSAL],
        'citation_validity': divide(sum(values(rows, 'valid_citations')), sum(values(rows, 'citation_count'))),
        'emitted_citations': sum(values(rows, 'citation_count')),
        'citation_faithfulness': divide(faithfulness['supported'], faithfulness['supported'] + faithfulness['unsupported']),
        'citation_faithfulness_cases': faithfulness['supported'] + faithfulness['unsupported'],
        'retrieval_recall_at_k': divide(sum(values(rows, 'retrieved_gold_spans')), sum(values(rows, 'gold_spans'))),
        'retrieval_gold_spans': sum(values(rows, 'gold_spans')),
        'unsupported_assertion_rate': divide(sum(values(rows, 'unsupported_assertions')), sum(values(rows, 'assertions'))),
        'unsupported_assertions': sum(values(rows, 'unsupported_assertions')),
        'audited_assertions': sum(values(rows, 'assertions')), 'audited_claims': len(values(rows, 'assertions')),
        'scope_violations': sum(values(rows, 'scope_violations')),
        'mean_latency_seconds': mean(latencies) if latencies else None,
        'median_latency_seconds': median(latencies) if latencies else None,
        'provider_completions': sum(values(rows, 'provider_completions')),
        'prompt_tokens': sum(values(rows, 'prompt_tokens')),
        'completion_tokens': sum(values(rows, 'completion_tokens')),
        'total_tokens': sum(values(rows, 'total_tokens')),
        'mean_tokens_per_successful_claim': mean(tokens) if tokens else None,
        'successful_claims_with_tokens': len(tokens), 'claims_with_cost': len(costs),
        'cost_usd': round(sum(costs), 8) if costs else None,
        'error_categories': dict(Counter(row['error_category'] for row in rows if row['error_category'])),
    }


def paired_deltas(rows: list[dict], samples: int = 2000) -> dict:
    pairs = {(row['method'], row['claim_id']): row for row in rows}
    debate = [row for row in rows if row['method'] == 'debate']
    summary = {}
    for baseline in ('zero-shot', 'rag'):
        grouped = defaultdict(list)
        for row in debate:
            comparison = pairs[(baseline, row['claim_id'])]
            grouped[row['doc_id']].append(int(row['correct']) - int(comparison['correct']))
        clusters = [(sum(values), len(values)) for _, values in sorted(grouped.items())]
        if not clusters:
            continue
        rng = Random(56)
        distribution = []
        for _ in range(samples):
            chosen = rng.choices(clusters, k=len(clusters))
            distribution.append(sum(score for score, _ in chosen) / sum(size for _, size in chosen))
        distribution.sort()
        per_case = [delta for group in grouped.values() for delta in group]
        summary[baseline] = {'accuracy_delta': mean(per_case), 'debate_only_correct': per_case.count(1),
                             'baseline_only_correct': per_case.count(-1), 'paired_contracts': len(clusters),
                             'bootstrap_95_interval': [distribution[int(.025 * samples)], distribution[int(.975 * samples) - 1]],
                             'bootstrap_samples': samples}
    return summary


def evaluate_rows(cases: list[dict], predictions: dict, assessments: dict) -> list[dict]:
    return [evaluation_row(case, method, predictions.get((method, case['claim_id']), {}),
                           assessments.get(case['claim_id'], {}).get(method))
            for method in METHODS for case in cases]
