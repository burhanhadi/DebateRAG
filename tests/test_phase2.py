"""Regression checks for citation offsets, scope, persistence, and provider payloads."""

from collections import defaultdict
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from src.corpus import ROOT, load_documents
from src.inference import ANSWER_SCHEMA, DEFAULT_MODEL, answer_question, generate, openrouter_model, probe_openrouter, validate_answer
from src.retrieval import SemanticIndex, build_index, search


class Phase2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = TemporaryDirectory()
        cls.addClassCleanup(cls.workspace.cleanup)
        cls.root = Path(cls.workspace.name)
        (cls.root / 'data').mkdir()
        for directory in ('raw', 'metadata'):
            (cls.root / 'data' / directory).symlink_to(ROOT / 'data' / directory, target_is_directory=True)
        cls.statistics = build_index('lexical', cls.root)

    def test_restore_offsets_and_cover_all_contracts(self):
        documents = {row['doc_id']: text for row, text in load_documents(self.root)}
        payloads = [json.loads(line) for line in (self.root / 'data/processed/lexical_chunks.jsonl').read_text().splitlines()]
        grouped = defaultdict(list)
        for chunk in payloads:
            self.assertEqual(chunk['text'], documents[chunk['doc_id']][chunk['start']:chunk['end']])
            self.assertLessEqual(chunk['token_count'], self.statistics['token_budget'])
            grouped[chunk['doc_id']].append(chunk)
        self.assertEqual(set(grouped), set(documents))
        self.assertEqual(len(grouped), 40)
        self.assertEqual(len({chunk['chunk_id'] for chunk in payloads}), len(payloads))
        for chunks in grouped.values():
            for current, following in zip(chunks, chunks[1:]):
                self.assertLess(current['start'], following['start'])
                self.assertLess(following['start'], current['end'])

    def test_scoped_search_for_every_contract(self):
        for row, _ in load_documents(self.root):
            doc_id = row['doc_id']
            with self.subTest(doc_id=doc_id):
                hits = search('lexical', doc_id, ['agreement party information contract'], root=self.root)
                self.assertTrue(hits)
                self.assertTrue(all(hit.chunk.doc_id == doc_id for hit in hits))

    def test_multi_query_rebuild_and_unknown_target(self):
        queries = ['New York City Department of Health', 'Mental Hygiene', 'New York City Department of Health']
        hits = search('lexical', 'nda004', queries, limit=3, root=self.root)
        self.assertTrue(hits)
        self.assertIn('Mental Hygiene', hits[0].chunk.text)
        self.assertEqual(len({hit.chunk.chunk_id for hit in hits}), len(hits))
        rebuilt = build_index('lexical', self.root)
        self.assertEqual(self.statistics['fingerprint'], rebuilt['fingerprint'])
        self.assertEqual(hits, search('lexical', 'nda004', queries, limit=3, root=self.root))
        with self.assertRaisesRegex(ValueError, 'Unknown contract'):
            search('lexical', 'nda999', ['agreement'], root=self.root)

    def test_citation_validation(self):
        hits = search('lexical', 'nda004', ['Mental Hygiene'], limit=1, root=self.root)
        evidence_id = hits[0].chunk.chunk_id
        reply = {'status': 'answered', 'answer': 'The Department is named.', 'citations': [evidence_id]}
        self.assertEqual(validate_answer(json.dumps(reply), hits), reply)
        reply['citations'] = ['nda000_chunk_000']
        with self.assertRaisesRegex(RuntimeError, 'outside the retrieved evidence'):
            validate_answer(json.dumps(reply), hits)
        self.assertEqual(answer_question('Any question?', [])['status'], 'insufficient_evidence')

    def test_openrouter_schema_with_mocked_http(self):
        settings = {'OPENROUTER_API_KEY': 'unit-test-token'}
        completion = {'model': 'openai/gpt-5.4-mini-2026-03-17', 'choices': [{'message': {'content': '{"ready":true}'}}]}
        with (patch('src.inference.setting', side_effect=lambda name, default='': settings.get(name, default)),
              patch('src.inference.urlopen', return_value=io.BytesIO(json.dumps(completion).encode())) as send):
            self.assertEqual(probe_openrouter(), completion['model'])
        request = send.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, 'https://openrouter.ai/api/v1/chat/completions')
        self.assertEqual(request.get_header('Authorization'), 'Bearer unit-test-token')
        self.assertEqual(body['model'], 'openai/gpt-5.4-mini')
        self.assertTrue(body['provider']['require_parameters'])
        self.assertEqual(body['response_format']['type'], 'json_schema')
        self.assertTrue(body['response_format']['json_schema']['strict'])

    def test_openrouter_stops_before_network_without_key(self):
        with patch('src.inference.setting', return_value=''), patch('src.inference.urlopen') as send:
            with self.assertRaisesRegex(ValueError, 'OPENROUTER_API_KEY'):
                generate('System', 'Prompt', schema=ANSWER_SCHEMA)
            send.assert_not_called()

    def test_openrouter_accepts_fixed_paid_models(self):
        with patch('src.inference.setting', return_value='anthropic/claude-sonnet-4.6'):
            self.assertEqual(openrouter_model(), 'anthropic/claude-sonnet-4.6')
        for model in ('openrouter/free', 'openrouter/auto', 'openai/gpt-oss-20b:free'):
            with self.subTest(model=model), patch('src.inference.setting', return_value=model):
                with self.assertRaisesRegex(ValueError, 'fixed paid model'):
                    openrouter_model()

    def test_openrouter_retries_short_rate_limit_once(self):
        error = HTTPError('https://openrouter.ai/', 429, 'rate limited', {'Retry-After': '2'}, io.BytesIO())
        data = {'choices': [{'message': {'content': 'ready'}}]}
        settings = {'OPENROUTER_API_KEY': 'unit-test-token'}
        with (patch('src.inference.setting', side_effect=lambda name, default='': settings.get(name, default)),
              patch('src.inference.sleep') as wait,
              patch('src.inference.urlopen', side_effect=[error, io.BytesIO(json.dumps(data).encode())]) as send):
            self.assertEqual(generate('System', 'Prompt'), 'ready')
        wait.assert_called_once_with(2)
        self.assertEqual(send.call_count, 2)

    def test_openrouter_reports_embedded_provider_error_without_message(self):
        data = {'error': {'code': 503, 'message': 'private upstream details'}}
        settings = {'OPENROUTER_API_KEY': 'unit-test-token'}
        with (patch('src.inference.setting', side_effect=lambda name, default='': settings.get(name, default)),
              patch('src.inference.urlopen', return_value=io.BytesIO(json.dumps(data).encode())) as send):
            with self.assertRaisesRegex(RuntimeError, f'503 for {DEFAULT_MODEL}') as caught:
                generate('System', 'Prompt')
        self.assertNotIn('private upstream details', str(caught.exception))
        send.assert_called_once()

    def test_semantic_backend_sends_document_filter(self):
        index = SemanticIndex.__new__(SemanticIndex)
        with patch.object(index, 'vectors', return_value=[[1.0, 0.0]]), patch.object(index, 'client', create=True) as client:
            collection = client.get_collection.return_value
            collection.query.return_value = {'ids': [['nda004_chunk_000']], 'distances': [[0.25]]}
            self.assertEqual(index.search('example_collection', 'nda004', 'agreement', 3), [('nda004_chunk_000', 0.75)])
            self.assertEqual(collection.query.call_args.kwargs['where'], {'doc_id': 'nda004'})


if __name__ == '__main__':
    unittest.main()
