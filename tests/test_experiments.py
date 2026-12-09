"""Regression checks for frozen predictions, grounding metrics and review exports."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.ablation import evidence_matched
from src.audit import adjudicate, audit_sample, blinded_rows, human_packet
from src.benchmark import load_benchmark
from src.experiments import latest_predictions, records
from src.metrics import FAILURE, covered_spans, evaluate_rows, method_metrics, paired_deltas, usage_total
from src.retrieval import search


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = load_benchmark()[0]['test']
        cls.case = cls.cases[0]
        hits = search('lexical', cls.case['target_doc_id'], [cls.case['claim']], 3)
        cls.prediction = {'execution_status': 'ok', 'target_doc_id': cls.case['target_doc_id'],
                          'method': 'debate', 'result': {'verdict': cls.case['gold_verdict'],
                                                       'citations': [hits[0].chunk.chunk_id], 'rationale': 'One clause.'},
                          'evidence': [asdict(hit) for hit in hits]}

    def test_resume_preserves_complete_attempts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'attempts.jsonl'
            path.write_bytes(b'{"method":"rag","claim_id":"x","execution_status":"failed"}\n'
                             b'{"method":"rag","claim_id":"x","execution_status":"ok"}\n{"unfinished":')
            rows = records(path)
            self.assertEqual(len(rows), 2)
            self.assertTrue(path.read_bytes().endswith(b'\n'))
            self.assertEqual(latest_predictions(rows)[('rag', 'x')]['execution_status'], 'ok')

    def test_joined_offset_coverage_and_scope(self):
        gold = [{'start': 10, 'end': 20}, {'start': 25, 'end': 29}]
        self.assertEqual(covered_spans(gold, [{'start': 5, 'end': 14}, {'start': 14, 'end': 22}]), 1)
        self.assertEqual(covered_spans(gold, [{'start': 5, 'end': 14}, {'start': 15, 'end': 22}]), 0)
        prediction = {**self.prediction, 'evidence': [{'chunk': {**self.prediction['evidence'][0]['chunk'], 'doc_id': 'nda999'}}]}
        rows = evaluate_rows([self.case], {('debate', self.case['claim_id']): prediction}, {})
        self.assertEqual(rows[-1]['scope_violations'], 1)
        self.assertEqual(rows[-1]['valid_citations'], 0)

    def test_execution_failure_in_denominator_and_paired_delta(self):
        rows = evaluate_rows([self.case], {('debate', self.case['claim_id']): self.prediction}, {})
        rag = method_metrics([rows[1]])
        self.assertEqual(rag['accuracy'], 0)
        self.assertEqual(rag['confusion'][self.case['gold_verdict']][FAILURE], 1)
        self.assertIsNone(rag['citation_validity'])
        self.assertEqual(paired_deltas(rows)['rag']['bootstrap_95_interval'], [1, 1])
        self.assertIsNone(usage_total([{'total_tokens': 10}, {}], 'total_tokens'))

    def test_audit_blinding_and_fields(self):
        predictions = {('debate', self.case['claim_id']): self.prediction}
        entries = blinded_rows(self.case, predictions)

        def model(system, prompt, *, schema):
            data = json.loads(prompt)
            self.assertEqual(list(data['outputs']), ['A'])
            self.assertNotIn('gold_verdict', data)
            self.assertNotIn('method', data['outputs']['A'])
            return json.dumps({'A': {'assertions': [{'text': 'A limited disclosure is allowed.', 'supported': True}],
                                     'citation_faithfulness': 'supported', 'retrieval_sufficiency': 'enough', 'note': 'Clause provided.'}})

        self.assertEqual(adjudicate(self.case, 'Contract', entries, model=model)['debate']['citation_faithfulness'], 'supported')

    def test_human_packet_is_stratified_and_preserves_review(self):
        sample = audit_sample(self.cases)
        self.assertEqual(len(sample), 10)
        self.assertEqual(len({case['gold_verdict'] for case in sample}), 4)
        case = sample[0]
        predictions = {('debate', case['claim_id']): self.prediction}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            human_packet(path, self.cases, predictions)
            sheet = path / 'human_audit.csv'
            original = sheet.read_text()
            self.assertNotIn('gold_verdict', original)
            self.assertNotIn('debate', original)
            sheet.write_text(original + '\n')
            human_packet(path, self.cases, predictions)
            self.assertEqual(sheet.read_text(), original + '\n')

    def test_evidence_matched_preserves_passage_order(self):
        original = [item['chunk']['chunk_id'] for item in self.prediction['evidence']]

        def run(method, claim, doc, title, backend, top_k, *, retrieve):
            self.assertEqual(method, 'rag')
            self.assertEqual([hit.chunk.chunk_id for hit in retrieve(backend, doc, [claim], top_k)], original)
            return {'result': self.prediction['result'], 'evidence': self.prediction['evidence']}

        row = evidence_matched(self.case, self.prediction, 'Agreement', {'backend': 'lexical', 'top_k': 3}, run=run)
        self.assertEqual(row['execution_status'], 'ok')
        self.assertEqual(row['passage_ids'], original)


if __name__ == '__main__':
    unittest.main()
