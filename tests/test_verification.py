"""Benchmark integrity and contract verification with deterministic model replies."""

from importlib.util import find_spec
import json
import unittest

from src.benchmark import DEV_COUNTS, TEST_COUNTS, load_benchmark
from src.retrieval import search
from src.verification import DebateAgents, VERDICT_SCHEMA, after_judge, baseline, build_debate_graph, parse_object


class VerificationTests(unittest.TestCase):
    def test_frozen_benchmark(self):
        splits, summary = load_benchmark()
        self.assertEqual(summary['counts'], {'development': DEV_COUNTS, 'test': TEST_COUNTS})
        self.assertEqual(len(splits['test']), 40)
        self.assertEqual(len(splits['development']), 8)
        self.assertEqual(summary['contracts'], {'development': 8, 'test': 32})

    def test_zero_shot_input_has_no_evidence(self):
        def model(system, prompt, *, schema):
            self.assertEqual(set(json.loads(prompt)), {'claim', 'contract_id', 'contract_title'})
            return json.dumps({'verdict': 'INSUFFICIENT_INFORMATION', 'rationale': 'No clause supplied.', 'citations': []})

        def retrieve(*args):
            self.fail('Zero-shot attempted retrieval.')

        result = baseline('zero-shot', 'Is Illinois law specified?', 'nda007', 'NDA', 'lexical', 3,
                          model=model, retrieve=retrieve)
        self.assertEqual(result['evidence'], [])

    def test_rag_uses_only_scoped_evidence(self):
        def model(system, prompt, *, schema):
            context = json.loads(prompt)
            ids = [entry['chunk_id'] for entry in context['evidence']]
            self.assertTrue(ids and all(item.startswith('nda007_') for item in ids))
            return json.dumps({'verdict': 'SUPPORTED', 'rationale': 'The agreement names Illinois.', 'citations': [ids[0]]})

        result = baseline('rag', 'Illinois law applies.', 'nda007', 'NDA', 'lexical', 3, model=model)
        self.assertEqual(result['result']['verdict'], 'SUPPORTED')

    def test_malformed_verdict_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'verdict'):
            parse_object('{"verdict":"UNKNOWN","rationale":"A clause.","citations":[]}', VERDICT_SCHEMA)

    def make_agents(self):
        calls = []

        def model(system, prompt, *, schema):
            role = system.split('.')[0]
            calls.append(role)
            context = json.loads(prompt)
            if role == 'ROLE: RETRIEVER':
                return json.dumps({'queries': ['department of health', 'New York']})
            self.assertTrue(context['evidence'])
            self.assertTrue(all(item['chunk_id'].startswith('nda004_') for item in context['evidence']))
            evidence = context['evidence'][0]['chunk_id']
            if role == 'ROLE: JUDGE':
                self.assertIn('pro', context)
                self.assertIn('con', context)
                self.assertEqual(len(context['history']), context['round'] - 1)
                return json.dumps({'verdict': 'SUPPORTED', 'rationale': 'The agreement identifies the Department.',
                                   'citations': [evidence], 'pro_faithfulness': 5, 'con_faithfulness': 4})
            return json.dumps({'argument': 'Consider the agreement heading.', 'citations': [evidence]})

        return DebateAgents(model, search), calls

    def initial_state(self, rounds):
        return {'claim': 'The agreement names the Department of Health.', 'doc_id': 'nda004',
                'title': 'Data agreement', 'backend': 'lexical', 'top_k': 3, 'max_rounds': rounds}

    def test_agent_rounds_and_judge_grounding(self):
        for rounds in (1, 2):
            with self.subTest(rounds=rounds):
                agents, calls = self.make_agents()
                state = self.initial_state(rounds)
                state.update(agents.retriever(state))
                for number in range(1, rounds + 1):
                    for role in (agents.pro, agents.con, agents.judge):
                        state.update(role(state))
                    self.assertEqual(after_judge(state), 'pro' if number < rounds else 'finish')
                self.assertEqual(len(state['history']), rounds)
                self.assertEqual(calls, ['ROLE: RETRIEVER', *(['ROLE: PRO', 'ROLE: CON', 'ROLE: JUDGE'] * rounds)])

    def test_missing_retrieval_finishes_without_debate(self):
        agents, calls = self.make_agents()
        agents.retrieve = lambda *args: []
        state = self.initial_state(2)
        for role in (agents.retriever, agents.pro, agents.con, agents.judge):
            state.update(role(state))
        self.assertEqual(after_judge(state), 'finish')
        self.assertEqual(state['round_count'], 0)
        self.assertEqual(state['result']['verdict'], 'INSUFFICIENT_INFORMATION')
        self.assertEqual(calls, ['ROLE: RETRIEVER'])

    @unittest.skipUnless(find_spec('langgraph'), 'LangGraph dependency is unavailable')
    def test_compiled_langgraph(self):
        agents, calls = self.make_agents()
        graph = build_debate_graph(agents)
        result = graph.invoke(self.initial_state(2), config={'recursion_limit': 12})
        self.assertEqual(result['round_count'], 2)
        self.assertEqual(len(calls), 7)
        self.assertIn('judge', graph.get_graph().draw_mermaid())


if __name__ == '__main__':
    unittest.main()
