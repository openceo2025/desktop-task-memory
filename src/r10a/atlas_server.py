"""Short-lived, loopback-only UI for inspecting local knowledge evidence."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
import secrets
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit
import webbrowser

from .atlas_reader import AtlasReader, RevisionChanged

MAX_REQUEST = 12_288
STATIC = {'': ('index.html', 'text/html; charset=utf-8'),
          'style.css': ('style.css', 'text/css; charset=utf-8'),
          'atlas.js': ('atlas.js', 'text/javascript; charset=utf-8'),
          'space.js': ('space.js', 'text/javascript; charset=utf-8')}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; "
       "img-src 'self'; media-src 'self'; connect-src 'self'; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


class AtlasSession:
    """Ephemeral capability; no listening interface, writes, or external assets."""
    def __init__(self, data_dir, *, allowed=lambda: True):
        self.reader = AtlasReader(Path(data_dir))
        self.allowed = allowed
        self.closed = threading.Event()
        self._close_lock = threading.Lock()
        self._closing = None
        token = secrets.token_urlsafe(32)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            server_version = 'R10-Atlas'
            sys_version = ''

            def log_message(self, *args):
                # Never log capabilities, positions, query strings or evidence.
                pass

            def setup(self):
                super().setup()
                self.connection.settimeout(8)

            def _send(self, body, mime, status=200, *, private=False):
                if private and (owner.closed.is_set() or not owner.allowed()):
                    body = b'{"code":"closed"}'
                    mime = 'application/json'
                    status = 423
                self.send_response(status)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Referrer-Policy', 'no-referrer')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Content-Security-Policy', CSP)
                self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
                self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
                self.send_header('X-Frame-Options', 'DENY')
                self.send_header('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
                self.end_headers()
                self.wfile.write(body)

            def _json(self, payload, status=200, private=False):
                self._send(json.dumps(payload, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8'),
                           'application/json; charset=utf-8', status, private=private)

            def _url(self):
                if self.headers.get('Host') != owner.host or self.headers.get('Sec-Fetch-Site') not in (None, 'same-origin', 'none'):
                    raise PermissionError()
                url = urlsplit(self.path)
                root = '/' + token + '/'
                if url.netloc or url.scheme or not url.path.startswith(root) or len(self.path) > 4096:
                    raise FileNotFoundError()
                query = parse_qs(url.query, max_num_fields=8)
                if any(len(v) != 1 for v in query.values()):
                    raise ValueError()
                return url.path[len(root):], {k: v[0] for k, v in query.items()}

            @staticmethod
            def _integer(packet, key, default=0):
                n = int(packet.get(key, default))
                if not 0 <= n <= 1_000_000:
                    raise ValueError()
                return n

            def _guard(self, handler):
                try:
                    path, query = self._url()
                    if owner.closed.is_set() or path.startswith('api/') and not owner.allowed():
                        self._json({'code': 'closed'}, 423)
                    else:
                        handler(path, query)
                except RevisionChanged:
                    self._json({'code': 'revision_changed'}, 409)
                except PermissionError:
                    self._json({'code': 'not_allowed'}, 403)
                except (FileNotFoundError, KeyError):
                    self._json({'code': 'missing'}, 404)
                except (ValueError, TypeError):
                    self._json({'code': 'invalid_or_unverified'}, 422)
                except sqlite3.Error:
                    self._json({'code': 'data_busy'}, 503)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                except OSError:
                    self._json({'code': 'unavailable'}, 409)

            def _get(self, path, query):
                if path in STATIC:
                    name, mime = STATIC[path]
                    body = files('r10a').joinpath('atlas', name).read_bytes()
                    self._send(body, mime)
                    return
                reader = owner.reader
                if path == 'api/status':
                    self._json({'state': 'open'}, private=True)
                    return
                if path == 'api/catalog':
                    self._json(reader.catalog(), private=True)
                    return
                revision, identity = query.get('r'), query.get('id')
                if not revision or not identity:
                    raise FileNotFoundError()
                slot, step = self._integer(query, 'entry'), self._integer(query, 'step')
                if path == 'api/detail':
                    self._json(reader.detail(revision, identity, slot, self._integer(query, 'offset')), private=True)
                elif path == 'api/neighbors':
                    self._json(reader.neighbors(revision, identity), private=True)
                elif path == 'api/image':
                    image = reader.image(revision, identity, slot, step, query.get('role'))
                    self._send(image, 'image/png', private=True)
                elif path == 'api/audio':
                    audio = reader.audio(revision, identity, slot, step, query.get('clip'))
                    self._send(audio, 'audio/wav', private=True)
                else:
                    raise FileNotFoundError()

            def do_GET(self):
                self._guard(self._get)

            def _post(self, path, query):
                if query or self.headers.get('Origin') != owner.origin:
                    raise PermissionError()
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError()
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= MAX_REQUEST:
                    raise ValueError()
                packet = json.loads(self.rfile.read(n))
                if not isinstance(packet, dict):
                    raise ValueError()
                if path == 'api/projection' and isinstance(packet.get('revision'), str):
                    self._json(owner.reader.project(packet['revision'], packet.get('axes')), private=True)
                elif path == 'api/close':
                    self._json({'state': 'closed'})
                    owner.close()
                else:
                    raise FileNotFoundError()

            def do_POST(self):
                self._guard(self._post)

        class Loopback(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = False

        self.server = Loopback(('127.0.0.1', 0), Handler)
        self.host = f'127.0.0.1:{self.server.server_port}'
        self.origin = 'http://' + self.host
        self.url = f'{self.origin}/{token}/'
        self.worker = threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': .1},
                                       daemon=True, name='r10-atlas-loopback')
        self.worker.start()

    def open(self):
        return webbrowser.open(self.url)

    def close(self, *, wait=False):
        with self._close_lock:
            if not self.closed.is_set():
                self.closed.set()

                def shutdown():
                    self.server.shutdown()
                    self.server.server_close()

                self._closing = threading.Thread(target=shutdown, name='r10-atlas-close', daemon=True)
                self._closing.start()
            worker=self._closing
        if wait and worker:
            worker.join(timeout=3)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close(wait=True)


def run_atlas(data_dir, *, open_browser=True):
    # Explicit --knowledge-viewer startup does not instantiate a Controller.
    # Terminal stays open for the lifetime of the capability.
    with AtlasSession(data_dir) as viewer:
        print('ローカル専用の記憶マップです。記録中は開かないでください。', flush=True)
        print(viewer.url, flush=True)
        if open_browser:
            viewer.open()
        try:
            viewer.closed.wait()
        except KeyboardInterrupt:
            pass
