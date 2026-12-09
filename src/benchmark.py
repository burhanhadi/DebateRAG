"""Validate frozen, document-disjoint contract claim verification splits."""

from collections import Counter
import hashlib
import json
from pathlib import Path

from src.corpus import ROOT, load_documents


TEST_COUNTS = {'SUPPORTED': 10, 'REFUTED': 10, 'CONDITIONAL': 12, 'INSUFFICIENT_INFORMATION': 8}
DEV_COUNTS = {label: 2 for label in TEST_COUNTS}
VERDICTS = tuple(TEST_COUNTS)


def load_benchmark(root: Path = ROOT) -> tuple[dict[str, list[dict]], dict]:
    directory = root / 'data/benchmark'
    manifest = json.loads((directory / 'manifest.json').read_bytes())
    documents = {record['doc_id']: (record, text) for record, text in load_documents(root)}
    splits, counts, ids, contract_ids = {}, {}, set(), {}
    for split, expected in [('development', DEV_COUNTS), ('test', TEST_COUNTS)]:
        filename = f'{split}.json'
        content = (directory / filename).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest['files'][filename]:
            raise ValueError(f'The frozen benchmark differs from its manifest: {filename}')
        cases = json.loads(content)
        counts[split] = dict(Counter(case['gold_verdict'] for case in cases))
        if counts[split] != expected:
            raise ValueError(f'Unexpected verdict counts in {filename}')
        contract_ids[split] = set()
        for case in cases:
            claim_id, target = case['claim_id'], case['target_doc_id']
            if claim_id in ids or not claim_id.startswith(f'{split}-'):
                raise ValueError(f'Invalid or duplicate claim ID: {claim_id}')
            ids.add(claim_id)
            if target not in documents or not case['claim'].strip() or not case['gold_rationale'].strip():
                raise ValueError(f'Invalid contract, claim or rationale for {claim_id}')
            metadata, text = documents[target]
            if metadata['dataset_id'] != case['dataset_id']:
                raise ValueError(f'Incorrect ContractNLI ID for {claim_id}')
            contract_ids[split].add(target)
            gold = case['gold_evidence']
            if bool(gold) == (case['gold_verdict'] == 'INSUFFICIENT_INFORMATION'):
                raise ValueError(f'Unexpected evidence presence for {claim_id}')
            for evidence in gold:
                start, end = evidence['start'], evidence['end']
                if not 0 <= start < end <= len(text) or text[start:end] != evidence['text']:
                    raise ValueError(f'Gold evidence does not match the original document for {claim_id}')
        splits[split] = cases
    overlap = contract_ids['development'] & contract_ids['test']
    if overlap:
        raise ValueError(f'Development and test share target contracts: {sorted(overlap)}')
    summary = {
        'version': manifest['version'], 'counts': counts,
        'contracts': {split: len(items) for split, items in contract_ids.items()},
        'gold_evidence_spans': sum(len(case['gold_evidence']) for cases in splits.values() for case in cases),
        'independent_review': 'pending',
    }
    return splits, summary
