"""`aether lsp` — Language Server Protocol over stdio for editors.

Implements the core LSP methods (initialize, textDocument/didOpen,
textDocument/didChange, textDocument/codeAction) backed by the Aether
type checker. Diagnostics use the AE code + message from the compiler;
code actions carry the `fix_patch` as a WorkspaceEdit.

Framing: Content-Length headers per the LSP specification.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .diagnostics import AETHER_VERSION, AetherError, Diagnostic, apply_patch
from .checker import Checker
from .lexer import tokenize
from .parser import parse

ROOT = Path(__file__).resolve().parent.parent


def _uri_to_path(uri: str) -> str:
    """Convert a file:// URI to a filesystem path (handles Windows drive letters)."""
    if not uri.startswith("file://"):
        return uri
    from urllib.parse import unquote, urlparse

    path = unquote(urlparse(uri).path)
    if path.startswith("/") and len(path) > 2 and path[2] == ":":
        path = path[1:]  # /C:/x/y.ae → C:/x/y.ae
    return path


class LspDocument:
    def __init__(self, uri: str, text: str, version: int) -> None:
        self.uri = uri
        self.text = text
        self.version = version
        self.diagnostics: list[dict] = []
        self.fix_patch: str | None = None

    def analyze(self) -> None:
        source_path = _uri_to_path(self.uri)
        tokens = []
        program = None
        try:
            tokens = tokenize(self.text, source_path)
            program = parse(tokens, source_path, self.text)
            diagnostics = Checker(program).check()
        except AetherError as exc:
            diagnostics = [exc.diagnostic]
        except Exception as exc:  # keep the editor alive on compiler bugs
            diagnostics = [
                Diagnostic(
                    "AE9999",
                    f"Internal compiler error: {type(exc).__name__}: {exc}",
                    hint="Please report this with the source file.",
                )
            ]

        from .cli import error_payload

        payload = error_payload(
            Path(source_path),
            {
                "diagnostics": diagnostics,
                "tokens": len(tokens),
                "parse_ms": 0,
                "check_ms": 0,
                "source": self.text,
                "program": program,
            },
            compact=False,
        )
        self.diagnostics = payload.get("diagnostics", [])
        self.fix_patch = payload.get("fix_patch")


def _diagnostic_to_lsp(diag: dict, line: int) -> dict:
    line = max(0, diag.get("line", 1) - 1)
    col = max(0, diag.get("column", 1) - 1)
    return {
        "range": {
            "start": {"line": line, "character": col},
            "end": {"line": line, "character": col + 80},
        },
        "severity": 1 if diag.get("severity") == "error" else 2,
        "code": diag.get("code", ""),
        "source": "aether",
        "message": diag.get("message", ""),
    }


class LspServer:
    def __init__(self) -> None:
        self.documents: dict[str, LspDocument] = {}
        self.shutdown_requested = False

    def _send(self, message: dict) -> None:
        body = json.dumps(message).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
        sys.stdout.buffer.write(body)
        sys.stdout.buffer.flush()

    def _publish_diagnostics(self, uri: str, version: int, diagnostics: list[dict]) -> None:
        lsp_diags = [_diagnostic_to_lsp(d, 0) for d in diagnostics]
        self._send({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "version": version, "diagnostics": lsp_diags},
        })

    def handle(self, method: str, params: dict, msg_id) -> dict | None:
        if method == "initialize":
            return {
                "jsonrpc": "2.0", "id": msg_id,
                "result": {
                    "capabilities": {
                        "textDocumentSync": 1,
                        "codeActionProvider": True,
                        "diagnosticProvider": {"interFileDependencies": False, "workspaceDiagnostics": False},
                    },
                    "serverInfo": {"name": "aether-lsp", "version": AETHER_VERSION},
                },
            }
        if method == "textDocument/didOpen":
            doc = params["textDocument"]
            document = LspDocument(doc["uri"], doc["text"], doc.get("version", 0))
            document.analyze()
            self.documents[doc["uri"]] = document
            self._publish_diagnostics(doc["uri"], doc.get("version", 0), document.diagnostics)
            return None
        if method == "textDocument/didChange":
            uri = params["textDocument"]["uri"]
            version = params.get("textDocument", {}).get("version", 0)
            if uri in self.documents:
                for change in params.get("contentChanges", []):
                    self.documents[uri].text = change["text"]
                self.documents[uri].version = version
                self.documents[uri].analyze()
                self._publish_diagnostics(uri, version, self.documents[uri].diagnostics)
            return None
        if method == "textDocument/codeAction":
            uri = params["textDocument"]["uri"]
            document = self.documents.get(uri)
            if not document or not document.fix_patch:
                return {"jsonrpc": "2.0", "id": msg_id, "result": []}
            # Apply the combined fix_patch to the document text and return the
            # full new text as one whole-document edit (LSP-native quickfix).
            new_text = apply_patch(document.fix_patch, document.text)
            if new_text is None:
                return {"jsonrpc": "2.0", "id": msg_id, "result": []}
            first_error = next(
                (d for d in document.diagnostics if d.get("severity") == "error"), None
            )
            lsp_diag = (
                _diagnostic_to_lsp(first_error, 0)
                if first_error
                else {
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 0, "character": 0},
                    }
                }
            )
            whole_document = {
                "start": {"line": 0, "character": 0},
                "end": {"line": len(document.text.splitlines()), "character": 0},
            }
            action = {
                "title": (
                    f"Aether: apply fix_patch ({first_error.get('code', '')})"
                    if first_error
                    else "Aether: apply fix_patch"
                ),
                "kind": "quickfix",
                "diagnostics": [lsp_diag],
                "edit": {
                    "documentChanges": [{
                        "textDocument": {"uri": uri, "version": document.version + 1},
                        "edits": [{
                            "range": whole_document,
                            "newText": new_text,
                        }],
                    }]
                },
            }
            return {"jsonrpc": "2.0", "id": msg_id, "result": [action]}
        if method == "shutdown":
            return {"jsonrpc": "2.0", "id": msg_id, "result": None}
        return None

    def run(self) -> int:
        reader = sys.stdin.buffer
        while not self.shutdown_requested:
            header = {}
            while True:
                line = reader.readline()
                if not line:
                    return 0
                line = line.strip()
                if not line:
                    break
                key, _, value = line.partition(b":")
                header[key.strip().lower().decode()] = value.strip().decode()
            if "content-length" not in header:
                continue
            length = int(header["content-length"])
            body = reader.read(length)
            if len(body) < length:
                return 0
            try:
                message = json.loads(body.decode("utf-8"))
            except (ValueError, json.JSONDecodeError):
                continue
            method = message.get("method", "")
            if method == "exit":
                return 0
            response = self.handle(method, message.get("params") or {}, message.get("id"))
            if response is not None:
                self._send(response)
        return 0


def run_lsp() -> int:
    return LspServer().run()
