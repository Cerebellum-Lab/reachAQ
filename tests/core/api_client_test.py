"""The local API client keeps working through odd lines and forgets finished nonces (B6-24)."""
import json
import socket
import threading

from reachaq.core.api.client import ApiClient


def _server(lines):
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def serve():
        conn, _ = listener.accept()
        with conn:
            conn.recv(65536)
            for line in lines:
                conn.sendall(line)
            threading.Event().wait(2)
        listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return port


def _response(nonce, result):
    return (json.dumps({"type": "response", "nonce": nonce, "result": result}) + "\n").encode()


def test_a_line_that_is_not_an_object_does_not_stop_the_reader():
    port = _server([b"[1, 2]\n", b"7\n", _response("n1", "success")])
    with ApiClient(port=port, timeout=3) as client:
        assert client.request("GET_STATUS", nonce="n1")["result"] == "success"


def test_a_final_response_releases_its_queue_and_a_pending_one_keeps_it():
    port = _server([_response("n1", "pending_with_notification"), _response("n1", "success")])
    with ApiClient(port=port, timeout=3) as client:
        assert client.request("START_ACQUISITION", nonce="n1")["result"] == "pending_with_notification"
        assert "n1" in client._responses
        assert client.wait_response("n1")["result"] == "success"
        assert "n1" not in client._responses
