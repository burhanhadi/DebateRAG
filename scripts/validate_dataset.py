"""Validate and optionally restore the 40 ContractNLI documents used by DebateRAG."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
LABELS = {'Entailment', 'Contradiction', 'NotMentioned'}
SPLITS = ('train', 'dev', 'test')


def load_subset(archive: ZipFile, selected_ids: set[int]) -> tuple[dict, dict, dict]:
    """Join the plan's numeric IDs to the original labeled documents."""
    documents, counts, hypotheses = {}, {}, None
    for split in SPLITS:
        data = json.loads(archive.read(f'contract-nli/{split}.json'))
        if hypotheses is None:
            hypotheses = data['labels']
        if data['labels'] != hypotheses or len(hypotheses) != 17:
            raise ValueError(f'{split}: unexpected ContractNLI hypothesis definitions')
        counts[split] = len(data['documents'])
        for document in data['documents']:
            source_id = document['id']
            if source_id in selected_ids:
                if source_id in documents:
                    raise ValueError(f'Duplicate source ID {source_id} in the archive')
                documents[source_id] = (split, document)
    missing = sorted(selected_ids - documents.keys())
    if missing:
        raise ValueError(f'Source IDs missing from the archive: {missing}')
    return documents, counts, hypotheses


def validate_document(document: dict, hypotheses: dict) -> tuple[bytes, Counter]:
    """Check source offsets and evidence references against the unmodified text."""
    source_id = document['id']
    text = document['text']
    if not text.strip() or '\ufffd' in text or '\x00' in text:
        raise ValueError(f'{source_id}: empty text or invalid extraction characters')
    spans = document['spans']
    if any(not 0 <= start < end <= len(text) for start, end in spans):
        raise ValueError(f'{source_id}: a character span lies outside the document')

    (annotation_set,) = document['annotation_sets']
    annotations = annotation_set['annotations']
    if annotations.keys() != hypotheses.keys():
        raise ValueError(f'{source_id}: annotations do not cover all hypotheses')

    label_counts = Counter()
    for hypothesis_id, annotation in annotations.items():
        label, evidence = annotation['choice'], annotation['spans']
        if label not in LABELS or bool(evidence) != (label != 'NotMentioned'):
            raise ValueError(f'{source_id}/{hypothesis_id}: unexpected label or evidence')
        if any(not 0 <= index < len(spans) for index in evidence):
            raise ValueError(f'{source_id}/{hypothesis_id}: invalid evidence span reference')
        label_counts[label] += 1
    return text.encode('utf-8'), label_counts


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def write_missing(outputs: dict[Path, bytes]) -> None:
    """Preflight all paths so existing differing documents are preserved."""
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f'Existing file differs from the restored data: {path}')
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open('xb') as file:
                file.write(content)
        except FileExistsError:
            if path.read_bytes() != content:
                raise


def run(archive_path: Path, write: bool) -> dict:
    mapping = json.loads((ROOT / 'data/metadata/subset_ids.json').read_text(encoding='utf-8'))
    expected_ids = {f'nda{number:03d}' for number in range(40)}
    if set(mapping) != expected_ids or len(set(mapping.values())) != len(expected_ids):
        raise ValueError('The subset mapping must assign 40 distinct source IDs to nda000 through nda039')

    with ZipFile(archive_path) as archive:
        bad_entry = archive.testzip()
        if bad_entry is not None:
            raise ValueError(f'ZIP integrity check failed at {bad_entry}')
        documents, archive_counts, hypotheses = load_subset(archive, set(mapping.values()))

    outputs, metadata = {}, []
    subset_splits, label_totals = Counter(), Counter()
    seen_texts = {}
    for doc_id, source_id in sorted(mapping.items()):
        split, document = documents[source_id]
        text, labels = validate_document(document, hypotheses)
        digest = hashlib.sha256(text).hexdigest()
        if digest in seen_texts:
            raise ValueError(f'Duplicate text in {doc_id} and {seen_texts[digest]}')
        seen_texts[digest] = doc_id
        filename = f'{doc_id}.txt'
        outputs[ROOT / 'data/raw' / filename] = text
        metadata.append({
            'doc_id': doc_id,
            'dataset_id': source_id,
            'title': document['file_name'],
            'source': 'ContractNLI (Koreeda & Manning, 2021)',
            'url': document['url'],
            'date': 'not stated' if doc_id == 'nda000' else None,
            'path': filename,
            'source_split': split,
            'source_document_type': document['document_type'],
            'word_count': len(document['text'].split()),
            'character_count': len(document['text']),
            'sha256_utf8': digest,
            'original_label_counts': dict(sorted(labels.items())),
        })
        subset_splits[split] += 1
        label_totals.update(labels)

    outputs[ROOT / 'data/metadata/documents.json'] = json_bytes(metadata)
    if write:
        write_missing(outputs)

    word_counts = [record['word_count'] for record in metadata]
    with archive_path.open('rb') as file:
        archive_digest = hashlib.file_digest(file, 'sha256').hexdigest()
    return {
        'archive_sha256': archive_digest,
        'archive_contracts_by_split': archive_counts,
        'subset_contracts': len(metadata),
        'subset_contracts_by_split': dict(subset_splits),
        'hypotheses_per_contract': len(hypotheses),
        'original_label_counts': dict(sorted(label_totals.items())),
        'words': {
            'min': min(word_counts), 'median': statistics.median(word_counts),
            'max': max(word_counts), 'total': sum(word_counts),
        },
        'matching_restored_text_files': sum(
            path.is_file() and path.read_bytes() == content
            for path, content in outputs.items() if path.suffix == '.txt'
        ),
        'matching_restored_metadata': (
            (ROOT / 'data/metadata/documents.json').is_file()
            and (ROOT / 'data/metadata/documents.json').read_bytes() == json_bytes(metadata)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'contract-nli.zip')
    parser.add_argument('--write', action='store_true', help='Restore any missing project files.')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.archive, args.write), indent=2))
    except (OSError, ValueError, BadZipFile, KeyError, TypeError) as error:
        parser.exit(1, f'Dataset validation failed: {error}\n')


if __name__ == '__main__':
    main()
