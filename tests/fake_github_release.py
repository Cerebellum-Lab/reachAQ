"""A stand-in for the GitHub Releases API, serving one release from a folder.

Used by the installer's release-mode tests, and runnable on its own for a
rig trial without a real GitHub release:

    python tests/fake_github_release.py --dir RELEASE_DIR --tag v4.2.0 \\
        --token-file FILE [--port 0]

It answers what tools/install/release_fetch.py asks, as GitHub does for a
private repository: the release JSON (releases/latest and releases/tags/<tag>)
and each asset (releases/assets/<id>), both only with the token as a Bearer
header, an asset with a 302 to a separate storage path that serves the file.
Every request is recorded with whether it carried an Authorization header,
so a test can check the token never reached the storage path.
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class FakeGitHubRelease:
    def __init__(self, folder: Path, tag: str, token: str,
                 repository: str = "Cerebellum-Lab/reachAQ", port: int = 0,
                 log_requests: bool = False):
        self.folder = Path(folder)
        self.tag = tag
        self.token = token
        self.repository = repository
        self.requests: list[dict] = []
        self.log_requests = log_requests
        self._server = ThreadingHTTPServer(("127.0.0.1", port), self._handler())
        self._thread = None

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _assets(self):
        files = sorted(path for path in self.folder.iterdir() if path.is_file())
        return [{
            "id": index,
            "name": path.name,
            "size": path.stat().st_size,
            "url": f"{self.url}/repos/{self.repository}/releases/assets/{index}",
            "browser_download_url": f"{self.url}/download/{self.tag}/{path.name}",
        } for index, path in enumerate(files, start=1)]

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body=b"", content_type="application/json", headers=()):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for key, value in headers:
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                authorization = self.headers.get("Authorization")
                fake.requests.append({"path": self.path, "authorization": authorization,
                                      "accept": self.headers.get("Accept")})
                if fake.log_requests:
                    # Whether a token came, never what it was.
                    print(json.dumps({"path": self.path,
                                      "authorization": authorization is not None,
                                      "token_matches": authorization == f"Bearer {fake.token}"}),
                          flush=True)
                base = f"/repos/{fake.repository}/releases"
                path = self.path.split("?", 1)[0]
                if path.startswith("/storage/"):
                    target = fake.folder / path[len("/storage/"):]
                    if authorization is not None:
                        # S3 refuses a second auth mechanism; so does this.
                        return self._send(400, b'{"message": "two auth mechanisms"}')
                    if not target.is_file():
                        return self._send(404)
                    return self._send(200, target.read_bytes(), "application/octet-stream")
                if authorization != f"Bearer {fake.token}":
                    return self._send(401, b'{"message": "Bad credentials"}')
                if path in (f"{base}/latest", f"{base}/tags/{fake.tag}"):
                    body = json.dumps({"tag_name": fake.tag, "assets": fake._assets()})
                    return self._send(200, body.encode())
                if path.startswith(f"{base}/assets/"):
                    if self.headers.get("Accept") != "application/octet-stream":
                        return self._send(415)
                    wanted = path.rsplit("/", 1)[1]
                    for asset in fake._assets():
                        if str(asset["id"]) == wanted:
                            location = f"{fake.url}/storage/{asset['name']}?X-Amz-Signature=fake"
                            return self._send(302, headers=[("Location", location)])
                return self._send(404, b'{"message": "Not Found"}')

        return Handler

    def start(self) -> "FakeGitHubRelease":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a folder as a fake GitHub release.")
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--repository", default="Cerebellum-Lab/reachAQ")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    token = args.token_file.read_text().strip()
    fake = FakeGitHubRelease(args.dir, args.tag, token, args.repository, args.port,
                             log_requests=True)
    # A background job of a non-interactive shell ignores SIGINT; stop on SIGTERM.
    signal.signal(signal.SIGTERM,
                  lambda *_: threading.Thread(target=fake._server.shutdown).start())
    print(f"REACHAQ_GITHUB_API_URL={fake.url}", flush=True)
    try:
        fake._server.serve_forever()
    except KeyboardInterrupt:
        pass
    fake._server.server_close()
    print(f"served {len(fake.requests)} requests", flush=True)


if __name__ == "__main__":
    main()
