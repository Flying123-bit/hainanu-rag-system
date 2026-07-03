from __future__ import annotations


import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse
from uuid import uuid4

from course_rag.app.formatting import serialize_answer
from course_rag.app.memory import ConversationMemory
from course_rag.app.system import CourseRAGSystem
from course_rag.app.web_ui import dashboard_html


class RagHttpServer:
    def __init__(self, rag: CourseRAGSystem, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.rag = rag
        self.host = host
        self.port = port

    def serve_forever(self) -> None:
        rag = self.rag
        sessions: Dict[str, ConversationMemory] = {}

        def memory_for(session_id: str) -> ConversationMemory:
            if session_id not in sessions:
                sessions[session_id] = ConversationMemory()
            return sessions[session_id]

        class Handler(BaseHTTPRequestHandler):
            def _text(self, status: int, body: str, content_type: str = "text/html; charset=utf-8") -> None:
                data = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _json(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

            def _stats_payload(self) -> Dict[str, Any]:
                return {
                    "stats": rag.kb.stats(),
                    "distribution": rag.kb.source_distribution(),
                    "documents": rag.kb.list_documents(limit=30),
                    "recent_events": rag.kb.recent_events(limit=20),
                }

            def do_GET(self) -> None:  # noqa: N802
                try:
                    path = urlparse(self.path).path
                    if path in {"/", "/dashboard"}:
                        self._text(200, dashboard_html())
                    elif path == "/health":
                        self._json(200, {"ok": True, "stats": rag.kb.stats()})
                    elif path == "/api/stats":
                        self._json(200, self._stats_payload())
                    else:
                        self._json(
                            404,
                            {
                                "error": "not_found",
                                "paths": ["/", "/health", "/api/stats", "/ask", "/audit", "/index"],
                            },
                        )
                except Exception as exc:
                    self._json(500, {"error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    data = self._read_json()
                    path = urlparse(self.path).path
                    if path == "/ask":
                        question = data.get("question", "")
                        top_k = int(data.get("top_k", 6))
                        session_id = str(data.get("session_id") or uuid4())
                        memory = memory_for(session_id)
                        memory.observe(question)
                        resolved_question = memory.resolve(question)
                        ans = rag.ask(resolved_question, top_k=top_k, profile=memory.profile())
                        memory.remember(question, resolved_question, ans)
                        payload = serialize_answer(ans)
                        payload.update(
                            {
                                "session_id": session_id,
                                "original_question": question,
                                "resolved_question": resolved_question,
                                "memory": memory.describe(),
                                "profile": memory.profile(),
                            }
                        )
                        self._json(200, payload)
                    elif path == "/audit":
                        question = data.get("question", "")
                        top_k = int(data.get("top_k", 8))
                        ans = rag.ask(question, top_k=top_k, allow_clarification=False)
                        payload = serialize_answer(ans)
                        payload["audit_summary"] = {
                            "query_plan": ans.diagnostics.get("query_plan", {}),
                            "answer_audit": ans.diagnostics.get("answer_audit", {}),
                            "retrieval_trace": ans.diagnostics.get("retrieval_trace", []),
                        }
                        self._json(200, payload)
                    elif path == "/index":
                        paths = [Path(p) for p in data.get("paths", [])]
                        result = rag.index(paths, delete_missing=bool(data.get("delete_missing", False)))
                        self._json(200, result)
                    elif path == "/api/session/clear":
                        session_id = str(data.get("session_id") or "")
                        if session_id in sessions:
                            sessions[session_id].clear()
                        self._json(200, {"ok": True, "session_id": session_id})
                    else:
                        self._json(404, {"error": "not_found"})
                except Exception as exc:
                    self._json(500, {"error": str(exc)})

            def log_message(self, fmt: str, *args: Any) -> None:
                print("[http]", fmt % args)

        server = ThreadingHTTPServer((self.host, self.port), Handler)
        print(f"[serve] http://{self.host}:{self.port}")
        print("[serve] GET / opens the visual RAG dashboard")
        print('[serve] POST /ask {"question":"..."}')
        print('[serve] POST /audit {"question":"..."}')
        server.serve_forever()
