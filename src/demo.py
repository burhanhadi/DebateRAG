"""Serve the DebateRAG showcase locally, or export a standalone benchmark replay."""

import argparse
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from src.benchmark import load_benchmark
from src.corpus import ROOT, load_documents
from src.evaluate import METHODS, verify
from src.inference import openrouter_model, setting, track_usage
from src.retrieval import snapshot_path
from src.verification import build_debate_graph


WEB = ROOT / 'web'
ARCHIVE = ROOT / 'results/phase5-6'
MAX_CLAIM = 2000
ASSETS = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'),
          '/app.js': ('app.js', 'text/javascript')}
REPORTS = ('analysis.txt', 'comparison.csv', 'class-metrics.csv', 'metrics.json', 'compiled-graph.mmd')
LIVE_SLOT = BoundedSemaphore()


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


@lru_cache(maxsize=1)
def showcase() -> dict:
    splits, summary = load_benchmark()
    documents = {
        record['doc_id']: {'id': record['doc_id'], 'title': record['title'], 'url': record['url'], 'text': text}
        for record, text in load_documents()
    }
    cases = {case['claim_id']: case for case in splits['test']}
    predictions: dict[str, dict] = {claim_id: {} for claim_id in cases}
    for line in (ARCHIVE / 'predictions.jsonl').read_bytes().splitlines():
        row = json.loads(line)
        predictions[row['claim_id']][row['method']] = row
    development = json.loads((ARCHIVE / 'development-two-round.json').read_bytes())
    dev_id = 'development-smoke'
    cases[dev_id] = {'claim': development['claim'], 'target_doc_id': development['target_doc_id']}
    predictions[dev_id] = {'debate': development}
    return {
        'documents': documents, 'cases': cases, 'predictions': predictions, 'benchmark': summary,
        'metrics': json.loads((ARCHIVE / 'metrics.json').read_bytes()),
        'reports': {name: (ARCHIVE / name).read_text(encoding='utf-8') for name in REPORTS},
        'development_id': dev_id,
    }


def configuration() -> dict:
    ready = bool(setting('OPENROUTER_API_KEY').strip())
    backends = [backend for backend in ('lexical', 'semantic') if snapshot_path(ROOT, backend).is_file()]
    try:
        model = openrouter_model()
    except ValueError as error:
        return {'ready': False, 'message': str(error), 'backends': backends}
    if not ready:
        message = 'Set OPENROUTER_API_KEY in the project .env to enable live runs.'
    elif 'lexical' not in backends:
        message = 'Build the keyword index to enable all live comparisons.'
    else:
        message = ''
    return {'ready': ready, 'model': model, 'backends': backends, 'message': message}


def validate_request(body: object) -> dict:
    if not isinstance(body, dict):
        raise ValueError('Send a JSON object.')
    claim = body.get('claim')
    doc = body.get('doc_id')
    method = body.get('method')
    backend = body.get('backend')
    top_k = body.get('top_k')
    rounds = body.get('rounds')
    if not isinstance(claim, str) or not 1 <= len(claim.strip()) <= MAX_CLAIM:
        raise ValueError(f'Enter a claim between 1 and {MAX_CLAIM} characters.')
    if not isinstance(doc, str) or doc not in showcase()['documents']:
        raise ValueError('Select a contract from the corpus.')
    if method not in (*METHODS, 'all') or backend not in ('lexical', 'semantic'):
        raise ValueError('Select a supported verification method and retrieval index.')
    if type(top_k) is not int or not 1 <= top_k <= 10 or type(rounds) is not int or rounds not in (1, 2):
        raise ValueError('Choose one or two rounds and a top-k between 1 and 10.')
    return {'claim': claim.strip(), 'doc_id': doc, 'method': method,
            'backend': backend, 'top_k': top_k, 'rounds': rounds}


class StreamingGraph:
    """Observe graph node updates while keeping the experiment's verify function unchanged."""

    def __init__(self, graph, emit):
        self.graph = graph
        self.emit = emit

    def invoke(self, initial: dict, *, config: dict) -> dict:
        state = initial.copy()
        for update in self.graph.stream(initial, config=config, stream_mode='updates'):
            for node, values in update.items():
                state.update(values)
                self.emit({'type': 'progress', 'method': 'debate', 'stage': node,
                           'round': state.get('round_count', 0) + (node in ('pro', 'con')),
                           'evidence_count': len(state.get('evidence', ()))})
        return state


@lru_cache(maxsize=1)
def compiled_graph():
    return build_debate_graph()


def live_events(payload: dict, emit) -> None:
    claim, doc = payload['claim'], payload['doc_id']
    title = showcase()['documents'][doc]['title']
    methods = ('debate', 'rag', 'zero-shot') if payload['method'] == 'all' else (payload['method'],)
    for method in methods:
        emit({'type': 'progress', 'method': method, 'stage': 'started'})
        with track_usage() as usage:
            try:
                graph = StreamingGraph(compiled_graph(), emit) if method == 'debate' else None
                row = verify(method, doc, title, claim, payload['backend'], payload['top_k'],
                             payload['rounds'], graph=graph)
                row['execution_status'] = 'ok'
            except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
                if isinstance(error, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                    raise
                row = {'execution_status': 'failed', 'error': str(error), 'method': method}
        emit({'type': 'result', 'method': method, 'value': {**row, 'usage': usage}})
    emit({'type': 'done'})


def export_demo(path: Path) -> None:
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    css = (WEB / 'style.css').read_text(encoding='utf-8')
    script = (WEB / 'app.js').read_text(encoding='utf-8')
    payload = json_bytes({**showcase(), 'runtime': {'ready': False, 'offline': True}}).decode('utf-8').replace('<', '\\u003c')
    html = html.replace('<link rel="stylesheet" href="/style.css">', f'<style>\n{css}\n</style>')
    html = html.replace('<script src="/app.js" defer></script>',
                        f'<script type="application/json" id="showcase-data">{payload}</script>\n<script>\n{script}\n</script>')
    path.write_text(html, encoding='utf-8')


class DemoHandler(BaseHTTPRequestHandler):
    """Serve a fixed set of assets and an explicit, same-origin live endpoint."""

    def send_bytes(self, status: HTTPStatus, content: bytes, media_type: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type(media_type))
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status: HTTPStatus, data: dict) -> None:
        self.send_bytes(status, json_bytes(data), 'application/json')

    def local_host(self) -> bool:
        return self.headers.get('Host') in {f'{host}:{self.server.server_port}' for host in ('127.0.0.1', 'localhost')}

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if not self.local_host():
            self.send_json(HTTPStatus.FORBIDDEN, {'error': 'Use the local showcase URL.'})
        elif path in ASSETS:
            filename, media_type = ASSETS[path]
            self.send_bytes(HTTPStatus.OK, (WEB / filename).read_bytes(), media_type)
        elif path == '/api/showcase':
            self.send_json(HTTPStatus.OK, {**showcase(), 'runtime': configuration()})
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {'error': 'Page unavailable.'})

    def do_POST(self) -> None:
        if self.path != '/api/verify':
            self.send_json(HTTPStatus.NOT_FOUND, {'error': 'Endpoint unavailable.'})
            return
        origin = self.headers.get('Origin')
        if not self.local_host() or (origin and origin != f'http://{self.headers.get("Host")}'):
            self.send_json(HTTPStatus.FORBIDDEN, {'error': 'Open DebateRAG from the local showcase URL.'})
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 1 <= size <= 16_384 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Send a JSON claim smaller than 16 KB.')
            payload = validate_request(json.loads(self.rfile.read(size)))
        except (ValueError, UnicodeError) as error:
            message = 'Send a valid JSON claim.' if isinstance(error, (json.JSONDecodeError, UnicodeError)) else str(error)
            self.send_json(HTTPStatus.BAD_REQUEST, {'error': message})
            return
        config = configuration()
        if not config['ready']:
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {'error': config['message']})
            return
        if payload['method'] != 'zero-shot' and payload['backend'] not in config['backends']:
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {'error': 'Build the selected retrieval index first.'})
            return
        if not LIVE_SLOT.acquire(blocking=False):
            self.send_json(HTTPStatus.TOO_MANY_REQUESTS, {'error': 'A live run is in progress. Try again when it finishes.'})
            return
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', content_type('application/x-ndjson'))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            live_events(payload, self.send_event)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            LIVE_SLOT.release()

    def send_event(self, event: dict) -> None:
        self.wfile.write(json_bytes(event) + b'\n')
        self.wfile.flush()


def content_type(media_type: str) -> str:
    return f'{media_type}; charset=utf-8'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--export', type=Path, metavar='HTML', help='Write the standalone replay to an HTML file.')
    args = parser.parse_args()
    if args.export:
        export_demo(args.export)
        print(f'Standalone showcase saved to {args.export}')
        return

    showcase()
    try:
        with ThreadingHTTPServer(('127.0.0.1', args.port), DemoHandler) as server:
            print(f'DebateRAG is running at http://127.0.0.1:{server.server_port}', flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        parser.exit(1, f'DebateRAG could not start the local server: {error}\n')


if __name__ == '__main__':
    main()
