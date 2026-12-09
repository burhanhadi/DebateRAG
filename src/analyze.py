"""Produce reproducible Phase 6 tables, figures and case-level analysis."""

import argparse
from collections import Counter
import csv
import json
from math import fsum
import os
from pathlib import Path
from tempfile import gettempdir

from src.audit import frozen_inputs
from src.benchmark import VERDICTS
from src.evaluate import METHODS
from src.experiments import digest, records
from src.metrics import FAILURE, divide, evaluate_rows, method_metrics, paired_deltas, usage_total


NAMES = {'zero-shot': 'Zero-shot', 'rag': 'Single-agent RAG', 'debate': 'DebateRAG'}
SHORT_LABELS = ('Supported', 'Refuted', 'Conditional', 'Insufficient', 'Failure')
COLORS = ('#557caa', '#178b85', '#193a67')


def load_assessments(directory: Path, predictions: dict) -> tuple[list[dict], dict]:
    audit_path = directory / 'automated_audit.jsonl'
    if not audit_path.is_file():
        return [], {}
    config = json.loads((directory / 'audit_config.json').read_bytes())
    if config['predictions_sha256'] != digest(directory / 'predictions.jsonl'):
        raise ValueError('Automated audit was generated for different predictions.')
    attempts = records(audit_path)
    latest = {row['claim_id']: row for row in attempts}
    assessments = {claim_id: row['assessments'] for claim_id, row in latest.items() if row['execution_status'] == 'ok'}
    for claim_id, by_method in assessments.items():
        for method in by_method:
            if predictions.get((method, claim_id), {}).get('execution_status') != 'ok':
                raise ValueError('An automated audit references an unavailable prediction.')
    return attempts, assessments


def human_review(directory: Path, rows: list[dict]) -> dict:
    path = directory / 'human_audit.csv'
    if not path.is_file():
        return {'status': 'packet_not_generated', 'selected_claims': 0, 'reviewed_outputs': 0}
    key = json.loads((directory / 'human_audit_key.json').read_bytes())
    selected = {value['claim_id'] for value in key.values()}
    index = {(row['claim_id'], row['method']): row for row in rows}
    reviewed, disagreements = set(), Counter()
    with path.open(encoding='utf-8', newline='') as file:
        for record in csv.DictReader(file):
            item = record['item']
            if item not in key:
                raise ValueError(f'Unknown item in human audit: {item}')
            verdict, reviewer = record['human_verdict'].strip(), record['reviewer'].strip()
            if not verdict or not reviewer:
                continue
            if verdict not in VERDICTS or item in reviewed:
                raise ValueError(f'Invalid or duplicate human review for {item}.')
            reviewed.add(item)
            pair = key[item]
            evaluation = index[(pair['claim_id'], pair['method'])]
            if verdict != evaluation['gold']:
                disagreements['benchmark_verdict'] += 1
            faith = record['human_citation_faithfulness'].strip()
            if faith and faith not in ('supported', 'unsupported', 'not_applicable'):
                raise ValueError(f'Invalid human citation faithfulness for {item}.')
            audited_faith = evaluation['citation_faithfulness']
            if faith and audited_faith and faith != audited_faith:
                disagreements['citation_faithfulness'] += 1
            if record['human_assertion_count'].strip() and record['human_unsupported_count'].strip():
                total = int(record['human_assertion_count'])
                unsupported = int(record['human_unsupported_count'])
                if not 0 <= unsupported <= total:
                    raise ValueError(f'Invalid human assertion counts for {item}.')
                if evaluation['assertions'] is not None and (total, unsupported) != (
                    evaluation['assertions'], evaluation['unsupported_assertions']
                ):
                    disagreements['assertion_counts'] += 1
    return {'status': 'complete' if reviewed == set(key) else 'pending', 'selected_claims': len(selected),
            'selected_outputs': len(key), 'reviewed_outputs': len(reviewed), 'disagreements': dict(disagreements)}


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(value) -> str:
    return 'N/A' if value is None else f'{100 * value:.1f}%'


def number(value, digits=2) -> str:
    return 'N/A' if value is None else f'{value:.{digits}f}'


def representative_cases(cases: list[dict], rows: list[dict], predictions: dict, audit: dict) -> list[str]:
    by_id = {case['claim_id']: case for case in cases}
    indexed = {(row['method'], row['claim_id']): row for row in rows}
    debate = [row for row in rows if row['method'] == 'debate']
    wins = [row for row in debate if row['correct'] and not indexed[('rag', row['claim_id'])]['correct']]
    fallback_wins = [row for row in debate if row['correct'] and row['gold'] == 'CONDITIONAL']
    losses = [row for row in debate if not row['correct']]
    representative = (wins or fallback_wins)[:2]
    categories = set()
    for row in losses + [row for row in rows if not row['correct']]:
        if row['error_category'] in categories or len(categories) >= 4:
            continue
        categories.add(row['error_category'])
        representative.append(row)
    sections = []
    for row in representative:
        case = by_id[row['claim_id']]
        row_id = (row['method'], row['claim_id'])
        prediction = predictions.get(row_id, {})
        result = prediction.get('result', {})
        lines = [f'{row["claim_id"]} ({row["doc_id"]}, {NAMES[row["method"]]})', case['claim'],
                 f'Gold {row["gold"]} · predicted {row["prediction"]}',
                 f'Gold rationale. {case["gold_rationale"]}',
                 f'Model rationale. {result.get("rationale", prediction.get("error", "Execution result unavailable."))}']
        if row['method'] == 'debate':
            lines.append(f'Single-agent RAG verdict {indexed[("rag", row["claim_id"])]["prediction"]}.')
        if row['error_category']:
            lines.append(f'Diagnostic category. {row["error_category"].replace("_", " ")}.')
        if result.get('citations'):
            lines.append('Cited passages. ' + ', '.join(result['citations']) + '.')
        if prediction.get('debate_history'):
            final_turn = prediction['debate_history'][-1]
            lines.extend(f'{role.title()}. {" ".join(final_turn[role]["argument"].split())[:480]}' for role in ('pro', 'con'))
        grade = audit.get(row['claim_id'], {}).get(row['method'])
        if grade:
            lines.append(f'Automated audit. {grade["note"]}')
            lines.extend(f'Unsupported assertion. {item["text"]}' for item in grade['assertions'] if not item['supported'])
        sections.append('\n'.join(lines))
    return sections


def report(config: dict, metrics: dict, cases: list[dict], rows: list[dict], predictions: dict, audit: dict) -> str:
    methods = metrics['methods']
    lines = ['DebateRAG Phase 5–6 results', '',
             f'{config["model"]} · {config["backend"]} retrieval at k={config["top_k"]} · {config["rounds"]} debate round(s)',
             f'{len(cases)} {config["split"]} claims · {len(rows)} architecture–claim evaluations', '', '1. Comparative results', '']
    for method, item in methods.items():
        lines.extend([
            f'{NAMES[method]}. {item["correct"]}/{item["claims"]} correct ({percent(item["accuracy"])}). '
            f'Macro-F1 {number(item["macro_f1"], 3)}. Conditional accuracy {percent(item["conditional_accuracy"])}.',
            f'Retrieval Recall@K {percent(item["retrieval_recall_at_k"])} across {item["retrieval_gold_spans"]} gold spans. '
            f'Citation faithfulness {percent(item["citation_faithfulness"])} across {item["citation_faithfulness_cases"]} cited, audited outputs.',
            f'Unsupported assertions {item["unsupported_assertions"]}/{item["audited_assertions"]} '
            f'({percent(item["unsupported_assertion_rate"])}). Mean successful-claim latency {number(item["mean_latency_seconds"])} s. '
            f'{item["total_tokens"]:,} recorded tokens and USD {number(item["cost_usd"], 4)} in recorded model charges.', '',
        ])
    lines.extend(['2. Paired accuracy and hypothesis', ''])
    for baseline, pair in metrics['paired_accuracy'].items():
        low, high = pair['bootstrap_95_interval']
        lines.append(f'DebateRAG vs {NAMES[baseline]}. {pair["accuracy_delta"] * 100:+.1f} percentage points '
                     f'with a 95% contract-bootstrap interval of [{low * 100:+.1f}, {high * 100:+.1f}]. '
                     f'DebateRAG alone was correct on {pair["debate_only_correct"]} claims and {NAMES[baseline]} alone on {pair["baseline_only_correct"]}.')
    versus_rag = metrics['paired_accuracy']['rag']
    low, high = versus_rag['bootstrap_95_interval']
    if low > 0:
        conclusion = 'This run supports higher end-to-end accuracy for DebateRAG than single-agent RAG.'
    elif high < 0:
        conclusion = 'This run favors single-agent RAG on end-to-end accuracy.'
    else:
        conclusion = 'The benchmark provides inconclusive evidence of an accuracy gain over single-agent RAG.'
    lines.extend(['', conclusion, 'DebateRAG also expands the retrieval queries. This comparison measures the combined system effect.'])
    grounding = [methods[method]['unsupported_assertion_rate'] for method in ('rag', 'debate')]
    if all(value is not None for value in grounding):
        lines.append(f'Automated review observed a {100 * (grounding[1] - grounding[0]):+.1f} percentage-point '
                     'change in unsupported assertions for DebateRAG relative to single-agent RAG.')
    matched = metrics.get('evidence_matched_ablation')
    if matched:
        lines.extend(['', '3. Exploratory evidence-matched comparison', '',
                      f'With the exact DebateRAG passages, single-agent RAG reached {matched["matched_rag_correct"]}/{matched["claims"]} '
                      f'correct ({percent(matched["matched_rag_accuracy"])}). DebateRAG reached {percent(matched["debate_accuracy"])} on the same claims.',
                      f'DebateRAG alone was correct on {matched["debate_only_correct"]} claims. '
                      f'Evidence-matched RAG alone was correct on {matched["matched_only_correct"]}. '
                      'The comparison holds retrieved text fixed and varies the reasoning pipeline.'])
    section = 4 if matched else 3
    lines.extend(['', f'{section}. Representative cases', '', '\n\n'.join(representative_cases(cases, rows, predictions, audit)) or 'No representative cases were available.',
                  '', f'{section + 1}. Measurement limits and review status', '',
                  'Execution failures count as errors in accuracy and class recall. Citation validity checks membership and agreement scope. '
                  'Faithfulness tests semantic grounding of emitted citations through automated review.',
                  'Gold-span recall requires full source offset coverage across retrieved chunks and is computed on successful retrieval runs with annotated spans. '
                  'Other relevant clauses can support a verdict and still miss an annotated span.',
                  'Automated review grades each anonymous output against the contract and is performed by an LLM. '
                  'When the auditor and candidate model match, shared biases and correlated errors can affect those grades.',
                  'The case-level diagnostics indicate plausible failure locations. They are based on annotated-span coverage, the debate citations and the Judge output.',
                  f'Human review status {metrics["human_review"]["status"]}. {metrics["human_review"]["reviewed_outputs"]} reviewed outputs '
                  f'across a sample of {metrics["human_review"]["selected_claims"]} claims.',
                  'The test set is frozen. Changes motivated by these examples require a separate, exploratory run.', ''])
    return '\n'.join(lines)


def chart_plots(directory: Path, methods: dict, top_k: int) -> None:
    os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'debaterag-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def finish(fig, name):
        fig.savefig(directory / name, dpi=180, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def grouped(ax, columns, labels, title):
        positions = list(range(len(columns)))
        for index, method in enumerate(METHODS):
            points = [x + (index - 1) * .24 for x in positions]
            values = [column[method] for column in columns]
            bars = ax.bar(points, [value or 0 for value in values], width=.23, color=COLORS[index], label=NAMES[method])
            ax.bar_label(bars, labels=['N/A' if value is None else f'{value:.1%}' for value in values], fontsize=8, padding=2)
        ax.set(title=title, xticks=positions, xticklabels=labels, ylim=(0, 1.12))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)

    def by_key(field):
        return {method: metrics[field] for method, metrics in methods.items()}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.3), layout='constrained')
    grouped(axes[0], [by_key(k) for k in ('accuracy', 'macro_f1', 'conditional_accuracy')],
            ['Accuracy', 'Macro-F1', 'Conditional'], 'Overall and conditional performance')
    grouped(axes[1], [{m: methods[m]['class_metrics'][label]['f1'] for m in METHODS} for label in VERDICTS],
            SHORT_LABELS[:4], 'F1 by verdict')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False, fontsize=9)
    finish(fig, 'performance.png')

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), layout='constrained')
    matrices = [methods[method]['confusion'] for method in METHODS]
    maximum = max(1, max(count for matrix in matrices for row in matrix.values() for count in row.values()))
    for ax, method, matrix in zip(axes, METHODS, matrices, strict=True):
        grid = [[matrix[truth][prediction] for prediction in (*VERDICTS, FAILURE)] for truth in VERDICTS]
        ax.imshow(grid, cmap='Blues', vmin=0, vmax=maximum)
        for i, counts in enumerate(grid):
            for j, value in enumerate(counts):
                ax.text(j, i, str(value), ha='center', va='center', color='white' if value > maximum * .58 else '#132f54')
        ax.set(title=NAMES[method], ylabel='Gold verdict', xlabel='Predicted verdict', xticks=range(5), yticks=range(4),
               yticklabels=SHORT_LABELS[:4])
        ax.set_xticklabels(SHORT_LABELS, rotation=30, ha='right')
    finish(fig, 'confusion-matrices.png')

    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.2), layout='constrained')
    grouped(axes[0, 0], [by_key('retrieval_recall_at_k'), by_key('citation_faithfulness')],
            [f'Recall@{top_k}', 'Faithfulness'], 'Evidence and citations')
    grouped(axes[0, 1], [{m: methods[m]['refusal'][stat] for m in METHODS} for stat in ('precision', 'recall', 'f1')],
            ['Precision', 'Recall', 'F1'], 'Insufficient-information refusal')
    grouped(axes[0, 2], [by_key('unsupported_assertion_rate')], ['Unsupported'], 'Audited factual assertions')
    for ax, field, title, digits in zip(axes[1], ('mean_latency_seconds', 'mean_tokens_per_successful_claim', 'cost_usd'),
                                        ('Mean latency, seconds', 'Mean model tokens per claim', 'Recorded model charges, USD'),
                                        (1, 0, 3), strict=True):
        measured = [methods[method][field] for method in METHODS]
        bars = ax.bar(['Zero-shot', 'RAG', 'DebateRAG'], [value or 0 for value in measured], color=COLORS)
        ax.bar_label(bars, labels=[number(value, digits) for value in measured], padding=3)
        ax.set(title=title, ylim=(0, max([value or 0 for value in measured] + [1e-6]) * 1.22))
        ax.grid(axis='y', alpha=.16)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3, frameon=False, fontsize=9)
    finish(fig, 'grounding-efficiency.png')


def analyze(directory: Path, *, plots: bool = True) -> dict:
    config, cases, predictions = frozen_inputs(directory)
    attempts, audit = load_assessments(directory, predictions)
    rows = evaluate_rows(cases, predictions, audit)
    if not rows:
        raise ValueError('The frozen run did not select any claims.')
    by_method = {method: method_metrics([row for row in rows if row['method'] == method]) for method in METHODS}
    prediction_attempts = records(directory / 'predictions.jsonl')
    audit_costs = [usage_total(row.get('usage', []), 'cost_usd', row['execution_status'] == 'ok') for row in attempts]
    prediction_costs = [usage_total(row.get('usage', []), 'cost_usd', row['execution_status'] == 'ok') for row in prediction_attempts]
    metrics = {'config': config, 'methods': by_method, 'paired_accuracy': paired_deltas(rows),
               'prediction_failures': sum(row['status'] != 'ok' for row in rows),
               'recorded_failed_attempts': sum(row['execution_status'] != 'ok' for row in prediction_attempts),
               'automated_audit_claims': len(audit), 'recorded_audit_cost_usd': reported_cost(audit_costs),
               'all_prediction_attempts_cost_usd': reported_cost(prediction_costs),
               'human_review': human_review(directory, rows)}
    ablation = directory / 'evidence-matched-metrics.json'
    if ablation.is_file():
        identity = json.loads((directory / 'evidence-matched-config.json').read_bytes())
        if identity['predictions_sha256'] != digest(directory / 'predictions.jsonl'):
            raise ValueError('The evidence-matched comparison was generated for different predictions.')
        metrics['evidence_matched_ablation'] = json.loads(ablation.read_bytes())
    (directory / 'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    save_csv(directory / 'claim-metrics.csv', rows)
    save_csv(directory / 'comparison.csv', [{'method': method, **{key: value for key, value in data.items()
                                                                 if not isinstance(value, dict)}} for method, data in by_method.items()])
    save_csv(directory / 'class-metrics.csv', [{'method': method, 'verdict': label, **stat}
                                              for method, data in by_method.items() for label, stat in data['class_metrics'].items()])
    (directory / 'analysis.txt').write_text(report(config, metrics, cases, rows, predictions, audit), encoding='utf-8')
    if plots:
        chart_plots(directory, by_method, config['top_k'])
    return metrics


def reported_cost(values: list) -> float | None:
    measured = [value for value in values if value is not None]
    return round(fsum(measured), 8) if measured else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    try:
        metrics = analyze(args.run, plots=not args.no_plots)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'DebateRAG: {error}\n')
    print(json.dumps({'run': str(args.run), 'prediction_failures': metrics['prediction_failures'],
                      'automated_audit_claims': metrics['automated_audit_claims'],
                      'human_review': metrics['human_review']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
