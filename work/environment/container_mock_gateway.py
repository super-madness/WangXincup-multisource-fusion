"""Container-only HTTP fixture. This does NOT run Qwen or any real LLM.

Mount outside the submission package and run after the normal entrypoint test.
The localhost fixture checks the structured-plan protocol and then lets the
real data-processing tools and validator run on the mounted data.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


requests_seen = []


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        valid = (self.path == '/v1/chat/completions'
                 and body.get('model') == 'local-protocol-fixture'
                 and body.get('response_format', {}).get('type') == 'json_schema')
        requests_seen.append({'path': self.path, 'valid_protocol': valid})
        if not valid:
            self.send_error(400, 'Fixture request mismatch')
            return
        plan = dict(variant='full', policy='balanced', state_mode=os.environ.get('B04_FIXTURE_STATE_MODE','weighted'),
                    retry_on_validation_error=True, reason='LOCAL MOCK; NOT REAL QWEN')
        result = {'choices': [{'message': {'content': json.dumps(plan)}}]}
        payload = json.dumps(result).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
Thread(target=server.serve_forever, daemon=True).start()
child_env = os.environ.copy()
child_env.update(LLM_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',
                 LLM_MODEL='local-protocol-fixture', LLM_API_KEY='fixture-only',
                 LLM_USE_JSON_SCHEMA='1', LLM_ENABLE_THINKING='0', LLM_AGENT_REQUIRED='1')
try:
    run = subprocess.run([sys.executable, '-B', '/app/program/solution/src/main.py',
                          '--task', 'all', '--test', '--out-dir', '/output',
                          '--evidence-dir', '/output/evidence'], env=child_env)
    summary = {'real_llm': False, 'transport': 'localhost HTTP fixture inside container',
               'exit_code': run.returncode, 'requests': requests_seen}
    Path('/output/mock_verification.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    if run.returncode or not requests_seen or not all(r['valid_protocol'] for r in requests_seen):
        raise SystemExit(run.returncode or 1)
finally:
    server.shutdown()
    server.server_close()
