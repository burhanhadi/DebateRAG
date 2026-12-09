"""Verify the Phase 7 replay data and live stream without calling the provider."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.demo import StreamingGraph, export_demo, live_events, showcase, validate_request
from src.retrieval import search
from src.verification import DebateAgents, build_debate_graph


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.request = {'claim': 'Illinois law governs the agreement.', 'doc_id': 'nda007',
                        'method': 'debate', 'backend': 'lexical', 'top_k': 3, 'rounds': 2}

    def test_replay_preserves_predictions_and_source_offsets(self):
        data = showcase()
        self.assertEqual(len(data['documents']), 40)
        self.assertEqual(sum(key.startswith('test-') for key in data['cases']), 40)
        self.assertEqual(len(data['predictions']), 41)
        failed = data['predictions']['test-030']['zero-shot']
        self.assertEqual(failed['execution_status'], 'failed')
        for predictions in data['predictions'].values():
            for run in predictions.values():
                for hit in run.get('evidence', []):
                    chunk = hit['chunk']
                    source = data['documents'][chunk['doc_id']]['text']
                    self.assertEqual(chunk['doc_id'], run['target_doc_id'])
                    self.assertEqual(source[chunk['start']:chunk['end']], chunk['text'])
        smoke = data['development_id']
        self.assertEqual(len(data['predictions'][smoke]['debate']['debate_history']), 2)
        self.assertNotIn('gold_verdict', data['cases'][smoke])

    def test_export_embeds_data_safely(self):
        dangerous_markup = '</script><script>wrong()</script>'
        with TemporaryDirectory() as directory, patch('src.demo.showcase', return_value={'text': dangerous_markup}):
            export_path = Path(directory) / 'demo.html'
            export_demo(export_path)
            page = export_path.read_text(encoding='utf-8')
        start = '<script type="application/json" id="showcase-data">'
        self.assertNotIn(dangerous_markup, page)
        self.assertNotIn('src="/app.js"', page)
        self.assertNotIn('href="/style.css"', page)
        data = json.loads(page.split(start, 1)[1].split('</script>', 1)[0])
        self.assertEqual(data, {'text': dangerous_markup, 'runtime': {'ready': False, 'offline': True}})

    def test_request_validates_claim_document_and_settings(self):
        self.assertEqual(validate_request(self.request), self.request)
        for key, value in [('claim', '  '), ('claim', 'x' * 2001), ('doc_id', '../.env'),
                           ('backend', 'unsupported'), ('top_k', 11), ('top_k', True), ('rounds', 3)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_request({**self.request, key: value})

    @unittest.skipUnless(find_spec('langgraph'), 'LangGraph dependency is unavailable')
    def test_live_debate_streams_rounds_and_final_verdict(self):
        def model(system, prompt, *, schema):
            context = json.loads(prompt)
            if system.startswith('ROLE: RETRIEVER.'):
                return json.dumps({'queries': ['governing law', 'Illinois']})
            citation = context['evidence'][0]['chunk_id']
            if system.startswith('ROLE: JUDGE.'):
                return json.dumps({'verdict': 'SUPPORTED', 'rationale': 'The agreement names Illinois.',
                                   'citations': [citation], 'pro_faithfulness': 5, 'con_faithfulness': 4})
            return json.dumps({'argument': 'Check the governing law clause.', 'citations': [citation]})

        graph = build_debate_graph(DebateAgents(model, search))
        events = []
        with patch('src.demo.compiled_graph', return_value=graph):
            live_events(self.request, events.append)
        self.assertEqual([event['stage'] for event in events if event['type'] == 'progress'],
                         ['started', 'retriever', 'pro', 'con', 'judge', 'pro', 'con', 'judge'])
        self.assertEqual([event['round'] for event in events if event.get('stage') == 'judge'], [1, 2])
        result = events[-2]['value']
        self.assertEqual(result['rounds_run'], 2)
        self.assertEqual(result['result']['verdict'], 'SUPPORTED')
        self.assertTrue(result['result']['citations'][0].startswith('nda007_'))
        self.assertEqual(events[-1], {'type': 'done'})

    @unittest.skipUnless(find_spec('langgraph'), 'LangGraph dependency is unavailable')
    def test_streaming_graph_finishes_without_evidence(self):
        agents = DebateAgents(lambda *args, **kwargs: '{"queries":["Illinois"]}', lambda *args: [])
        events = []
        state = StreamingGraph(build_debate_graph(agents), events.append).invoke({
            'claim': self.request['claim'], 'doc_id': 'nda007', 'title': 'Agreement',
            'backend': 'lexical', 'top_k': 3, 'max_rounds': 2,
        }, config={'recursion_limit': 12})
        self.assertEqual(state['result']['verdict'], 'INSUFFICIENT_INFORMATION')
        self.assertEqual(state['history'], [])
        self.assertEqual(state['round_count'], 0)
        self.assertEqual(events[0]['evidence_count'], 0)


if __name__ == '__main__':
    unittest.main()
