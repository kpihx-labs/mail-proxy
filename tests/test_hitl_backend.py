"""Universal HITL contract: request/response shape, both backends, locked fields,
HMAC tampering and fail-closed timeouts."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Self

import pytest

from mail_proxy import cli, config, hitl
from mail_proxy.actions.registry import REGISTRY
from mail_proxy.exceptions import MailProxyError
from mail_proxy.hitl_backend import (
    ALLOWED_STATUS,
    ApprovalError,
    ApprovalRequest,
    ApprovalResponse,
    ExternalBackend,
    HitlProvider,
    LocalWebBackend,
    LockedFieldError,
    build_request,
    canonical_json,
    provider_from_env,
    sign_response,
    validate_edited_payload,
    verify_response,
)

SECRET = "test-signing-secret"
TOKEN = "test-bearer-token"

REQUEST_KEYS = {
    "request_id",
    "service",
    "action",
    "actor",
    "rationale",
    "payload",
    "original_payload",
    "display_context",
    "locked_fields",
    "review_mode",
    "risk_level",
    "expires_at",
    "created_at",
    "callback_url",
}
RESPONSE_KEYS = {
    "request_id",
    "status",
    "payload",
    "comment",
    "edited",
    "reviewer",
    "signature",
    "nonce",
    "timestamp",
}


@pytest.fixture(autouse=True)
def clean_hitl_env(monkeypatch):
    """Keep HITL_* env vars isolated from the host for every test."""
    for key in (
        "HITL_BACKEND",
        "HITL_URL",
        "HITL_TOKEN",
        "HITL_SIGNING_SECRET",
        "HITL_TIMEOUT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("webbrowser.open", lambda url: None)
    yield


@pytest.fixture(autouse=True)
def no_browser_launch(monkeypatch):
    """Default local-web tests never launch a real browser."""
    monkeypatch.setattr("webbrowser.open", lambda url: None)
    yield


def _signed_response(request: ApprovalRequest, **overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "request_id": request.request_id,
        "status": "approved",
        "payload": dict(request.original_payload),
        "comment": "looks good",
        "edited": False,
        "reviewer": "reviewer-1",
    }
    fields.update(overrides)
    response = ApprovalResponse(**fields)
    sign_response(response, SECRET)
    return response.to_dict()


class _FakeHitlCore:
    """Local HTTP stand-in for hitl-core serving POST /approvals and GET polls."""

    def __init__(
        self,
        script: list[Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
        *,
        secret: str = SECRET,
        token: str = TOKEN,
    ) -> None:
        self.script = list(script or [])
        self.secret = secret
        self.token = token
        self.posted: list[dict[str, Any]] = []
        self.auth_headers: list[str | None] = []
        self.get_calls = 0
        core = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                core.auth_headers.append(self.headers.get("Authorization"))
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path != "/approvals":
                    self._json(404, {"error": "not found"})
                    return
                core.posted.append(body)
                self._json(201, {"request_id": body["request_id"], "status": "pending"})

            def do_GET(self) -> None:
                core.auth_headers.append(self.headers.get("Authorization"))
                core.get_calls += 1
                if not self.path.startswith("/approvals/"):
                    self._json(404, {"error": "not found"})
                    return
                if core.script:
                    step = core.script.pop(0)
                    self._json(200, step(core.posted[-1] if core.posted else {}))
                else:
                    self._json(200, {"status": "pending"})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{int(self.server.server_address[1])}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _make_request(**overrides: Any) -> ApprovalRequest:
    payload = {
        "account_id": "poly",
        "to": ["team@example.org"],
        "subject": "Hello",
        "meta": {"thread": "t1"},
    }
    data: dict[str, Any] = {
        "service": "mail-proxy",
        "action": "message-send",
        "actor": "agent-1",
        "rationale": "Send outbound message",
        "payload": payload,
        "locked_fields": ["to", "meta.thread"],
        "review_mode": "card",
        "risk_level": "high",
    }
    data.update(overrides)
    return ApprovalRequest(**data)


# ── Contract shape, signing and locked fields ─────────────────────────────────


def test_contract_request_and_response_fields():
    request = _make_request()
    data = request.to_dict()
    assert REQUEST_KEYS <= set(data)
    assert ApprovalRequest.from_dict(data).to_dict() == data
    assert data["original_payload"] == data["payload"]
    assert data["original_payload"] is not data["payload"]
    request.validate()

    response = ApprovalResponse(
        request_id=request.request_id, status="adjusted", payload={"subject": "Hi"}
    )
    assert RESPONSE_KEYS == set(response.to_dict())
    assert (
        ApprovalResponse.from_dict(response.to_dict()).to_dict() == response.to_dict()
    )
    assert response.status in ALLOWED_STATUS
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_hmac_sign_and_verify_tamper():
    response = ApprovalResponse(
        request_id="req-12345678", status="adjusted", payload={"body": "Edited"}
    )
    sign_response(response, SECRET)
    assert verify_response(response, SECRET)
    assert not verify_response(response, "wrong-secret")

    for field in ("comment", "status", "payload", "reviewer", "nonce"):
        original = getattr(response, field)
        setattr(response, field, "tampered")
        assert not verify_response(response, SECRET), field
        setattr(response, field, original)
    assert verify_response(response, SECRET)


def test_locked_fields_top_level_and_dotted():
    original = {"to": "a@example.org", "meta": {"thread": "t1"}, "body": "hi"}
    validate_edited_payload(
        original, {**original, "body": "edited"}, ["to", "meta.thread"]
    )
    with pytest.raises(LockedFieldError, match="locked field modified: to"):
        validate_edited_payload(original, {**original, "to": "b@example.org"}, ["to"])
    with pytest.raises(LockedFieldError, match="meta.thread"):
        validate_edited_payload(
            original, {"to": "a@example.org", "meta": {"thread": "t2"}}, ["meta.thread"]
        )


def test_hitl_config_defaults_and_env(monkeypatch):
    cfg = config.hitl_config()
    assert cfg.backend == "local-web"
    assert cfg.timeout == 600.0
    assert isinstance(provider_from_env(), LocalWebBackend)

    monkeypatch.setenv("HITL_BACKEND", "external")
    monkeypatch.setenv("HITL_URL", "http://approval.example")
    monkeypatch.setenv("HITL_TOKEN", TOKEN)
    monkeypatch.setenv("HITL_SIGNING_SECRET", SECRET)
    monkeypatch.setenv("HITL_TIMEOUT", "12.5")
    cfg = config.hitl_config()
    assert cfg == config.HitlConfig(
        backend="external",
        url="http://approval.example",
        token=TOKEN,
        signing_secret=SECRET,
        timeout=12.5,
    )
    assert isinstance(provider_from_env(), ExternalBackend)

    monkeypatch.setenv("HITL_BACKEND", "bogus")
    with pytest.raises(MailProxyError, match="Unknown HITL_BACKEND"):
        config.hitl_config()


# ── ExternalBackend ───────────────────────────────────────────────────────────


def test_external_backend_requires_config():
    with pytest.raises(ApprovalError, match="HITL_URL"):
        ExternalBackend("", "", "")
    with pytest.raises(ApprovalError, match="HITL_TOKEN"):
        ExternalBackend("http://approval.example", "", SECRET)


def test_external_backend_round_trip():
    req = _make_request()
    edited = {**req.payload, "subject": "Edited subject"}
    with _FakeHitlCore(
        script=[
            lambda _: {"status": "pending"},
            lambda posted: {
                "status": "adjusted",
                "response": _signed_response(
                    ApprovalRequest.from_dict(posted),
                    status="adjusted",
                    payload=edited,
                    edited=True,
                    comment="tightened subject",
                ),
            },
        ]
    ) as core:
        backend = ExternalBackend(
            core.url, TOKEN, SECRET, timeout=2, poll_interval=0.01
        )
        assert isinstance(backend, HitlProvider)
        result = backend.request_approval(req)

    assert result.status == "adjusted"
    assert result.payload == edited
    assert result.edited is True
    assert result.comment == "tightened subject"
    assert verify_response(result, SECRET)
    assert len(core.posted) == 1
    assert REQUEST_KEYS <= set(core.posted[0])
    assert core.posted[0]["service"] == "mail-proxy"
    assert core.posted[0]["action"] == "message-send"
    assert core.posted[0]["locked_fields"] == ["to", "meta.thread"]
    assert core.auth_headers and all(h == f"Bearer {TOKEN}" for h in core.auth_headers)
    assert core.get_calls == 2


def test_external_backend_tampered_signature():
    req = _make_request()
    with _FakeHitlCore(
        script=[
            lambda posted: {
                "status": "approved",
                "response": {
                    **_signed_response(ApprovalRequest.from_dict(posted)),
                    "comment": "tampered after signing",
                },
            }
        ]
    ) as core:
        backend = ExternalBackend(
            core.url, TOKEN, SECRET, timeout=2, poll_interval=0.01
        )
        with pytest.raises(ApprovalError, match="invalid HITL signature"):
            backend.request_approval(req)


def test_external_backend_locked_field_enforced():
    req = _make_request()
    with _FakeHitlCore(
        script=[
            lambda posted: {
                "status": "adjusted",
                "response": _signed_response(
                    ApprovalRequest.from_dict(posted),
                    status="adjusted",
                    payload={**req.payload, "to": ["attacker@example.org"]},
                    edited=True,
                ),
            }
        ]
    ) as core:
        backend = ExternalBackend(
            core.url, TOKEN, SECRET, timeout=2, poll_interval=0.01
        )
        with pytest.raises(LockedFieldError, match="locked field modified: to"):
            backend.request_approval(req)


def test_external_backend_timeout():
    req = _make_request()
    with _FakeHitlCore() as core:  # always pending
        backend = ExternalBackend(
            core.url, TOKEN, SECRET, timeout=0.12, poll_interval=0.02
        )
        with pytest.raises(ApprovalError, match="approval timed out"):
            backend.request_approval(req)
    assert core.get_calls >= 2


# ── LocalWebBackend (unchanged loopback HTTPServer) ───────────────────────────


def _local_review_url(monkeypatch, box: dict) -> str:
    def fake_print(*args, **kwargs):
        for arg in args:
            if isinstance(arg, str) and "http://127.0.0.1" in arg:
                box["url"] = arg.strip().split(" ")[-1]

    monkeypatch.setattr(hitl, "print", fake_print, raising=False)


def _submit_local(url: str, body: dict[str, Any]) -> None:
    port = url.split(":")[2].split("/")[0]
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/submit",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req, timeout=2).read()


def test_local_web_backend_round_trip(monkeypatch):
    box: dict = {}
    _local_review_url(monkeypatch, box)
    req = build_request(
        "message-send",
        {"to": ["a@example.org"], "subject": "Hi"},
        locked_fields=("to",),
        timeout=3,
    )
    backend = LocalWebBackend(timeout=3, signing_secret=SECRET)
    worker = threading.Thread(
        target=lambda: box.setdefault("done", backend.request_approval(req))
    )
    worker.start()
    deadline = time.monotonic() + 5
    while "url" not in box and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "url" in box
    assert urllib.request.urlopen(box["url"], timeout=2).status == 200

    edited = {"to": ["a@example.org"], "subject": "Hi (edited)"}
    _submit_local(
        box["url"],
        {
            "id": req.request_id,
            "status": "approved",
            "payload": edited,
            "comment": "ok",
            "edited": True,
        },
    )
    worker.join(timeout=5)
    result = box["done"]
    assert isinstance(result, ApprovalResponse)
    assert result.status == "approved"
    assert result.payload == edited
    assert result.edited is True
    assert result.reviewer == "local-web"
    assert verify_response(result, SECRET)


def test_local_web_backend_locked_field_enforced(monkeypatch):
    box: dict = {}
    _local_review_url(monkeypatch, box)
    req = build_request(
        "message-delete",
        {"uids": [42], "folder": "INBOX"},
        locked_fields=("uids",),
        timeout=3,
    )
    backend = LocalWebBackend(timeout=3)
    worker = threading.Thread(
        target=lambda: box.update({"error": _capture_error(backend, req)})
    )
    worker.start()
    deadline = time.monotonic() + 5
    while "url" not in box and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "url" in box
    _submit_local(
        box["url"],
        {
            "id": req.request_id,
            "status": "adjusted",
            "payload": {"uids": [99], "folder": "INBOX"},
            "edited": True,
        },
    )
    worker.join(timeout=5)
    assert isinstance(box["error"], LockedFieldError)


def _capture_error(backend: LocalWebBackend, request: ApprovalRequest) -> ApprovalError:
    try:
        backend.request_approval(request)
    except ApprovalError as exc:
        return exc
    raise AssertionError("expected an ApprovalError")


# ── request_approval integration (env selection + fail closed) ────────────────


def test_request_approval_defaults_to_local_web(monkeypatch):
    assert isinstance(provider_from_env(), LocalWebBackend)
    monkeypatch.setattr(hitl, "HITL_TIMEOUT", 0.05)
    response = hitl.request_approval("raw", {"command": "STATUS"})
    assert isinstance(response, ApprovalResponse)
    assert response.status == "rejected"
    assert "timeout" in response.comment.lower()


def test_request_approval_external_via_env(monkeypatch):
    req_payload = {"account_id": "poly", "to": ["a@example.org"], "subject": "Hi"}
    with _FakeHitlCore(
        script=[
            lambda posted: {
                "status": "approved",
                "response": _signed_response(
                    ApprovalRequest.from_dict(posted),
                    status="approved",
                    payload={**req_payload, "subject": "Approved"},
                    edited=True,
                ),
            }
        ]
    ) as core:
        monkeypatch.setenv("HITL_BACKEND", "external")
        monkeypatch.setenv("HITL_URL", core.url)
        monkeypatch.setenv("HITL_TOKEN", TOKEN)
        monkeypatch.setenv("HITL_SIGNING_SECRET", SECRET)
        monkeypatch.setenv("HITL_TIMEOUT", "2")
        response = hitl.request_approval(
            "message-send", req_payload, locked_fields=("to",), actor="agent-1"
        )

    assert response.status == "approved"
    assert response.payload["subject"] == "Approved"
    assert response.edited is True
    assert core.posted[0]["actor"] == "agent-1"
    assert core.posted[0]["locked_fields"] == ["to"]


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        (
            lambda posted: {
                "status": "approved",
                "response": {
                    **_signed_response(ApprovalRequest.from_dict(posted)),
                    "comment": "tampered",
                },
            },
            "signature",
        ),
        (
            lambda posted: {
                "status": "adjusted",
                "response": _signed_response(
                    ApprovalRequest.from_dict(posted),
                    status="adjusted",
                    payload={**posted["payload"], "to": ["other@example.org"]},
                    edited=True,
                ),
            },
            "locked field",
        ),
    ],
)
def test_request_approval_external_fails_closed_on_tamper_or_lock(
    monkeypatch, script: Callable, expected: str
):
    payload = {"to": ["a@example.org"], "subject": "Hi"}
    with _FakeHitlCore(script=[script]) as core:
        monkeypatch.setenv("HITL_BACKEND", "external")
        monkeypatch.setenv("HITL_URL", core.url)
        monkeypatch.setenv("HITL_TOKEN", TOKEN)
        monkeypatch.setenv("HITL_SIGNING_SECRET", SECRET)
        monkeypatch.setenv("HITL_TIMEOUT", "2")
        response = hitl.request_approval("message-send", payload, locked_fields=("to",))
    assert response.status == "rejected"
    assert expected in response.comment.lower()


def test_request_approval_external_timeout_fails_closed(monkeypatch):
    with _FakeHitlCore() as core:  # always pending
        monkeypatch.setenv("HITL_BACKEND", "external")
        monkeypatch.setenv("HITL_URL", core.url)
        monkeypatch.setenv("HITL_TOKEN", TOKEN)
        monkeypatch.setenv("HITL_SIGNING_SECRET", SECRET)
        monkeypatch.setenv("HITL_TIMEOUT", "0.12")
        response = hitl.request_approval("raw", {"command": "STATUS"}, provider=None)
    assert response.status == "rejected"
    assert "timed out" in response.comment.lower()


def test_request_approval_accepts_explicit_provider():
    req_payload = {"to": ["a@example.org"]}

    class _StubProvider:
        def request_approval(self, request: ApprovalRequest) -> ApprovalResponse:
            assert request.locked_fields == ["to"]
            return ApprovalResponse(
                request_id=request.request_id,
                status="approved",
                payload=request.payload,
            )

    response = hitl.request_approval(
        "message-send", req_payload, locked_fields=("to",), provider=_StubProvider()
    )
    assert response.status == "approved"


# ── CLI identity-field lock (preflight read-back) ─────────────────────────────


def test_cli_passes_preflight_identity_fields_as_locked_fields(monkeypatch, tmp_path):
    """The CLI locks @require_preflight identity_fields across the HITL boundary."""
    captured: dict[str, Any] = {}

    class _FakeImap:
        def message_exists(self, uid, folder):
            return uid == 42

        def fetch_summaries(self, uids, folder):
            return []

    class _FakeClient:
        def imap(self):
            return _FakeImap()

        def close(self):
            return None

    monkeypatch.setattr(cli, "ensure_env", lambda account_id=None: None)
    monkeypatch.setattr(cli, "MailClient", lambda account_id=None: _FakeClient())
    monkeypatch.setattr(cli, "AUTOSAVE_DIR", tmp_path)

    def fake_request_approval(action, payload, **kwargs):
        captured.update(kwargs)
        captured["action"] = action
        # Reviewer tries to swap the preflighted target UID.
        return ApprovalResponse(
            request_id="req-12345678",
            status="approved",
            payload={**payload, "uids": [99]},
            comment="approved",
        )

    monkeypatch.setattr(cli, "request_approval", fake_request_approval)
    with pytest.raises(SystemExit) as exc:
        cli._execute(
            REGISTRY["message-delete"],
            '{"account_id":"poly","uids":[42]}',
            None,
            "json",
        )
    assert exc.value.code == 1
    assert tuple(captured["locked_fields"]) == ("uids", "folder")
    assert captured["rationale"] == "Execute message-delete"
