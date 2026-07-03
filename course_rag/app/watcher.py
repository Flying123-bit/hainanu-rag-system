from __future__ import annotations


import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

from course_rag.app.system import CourseRAGSystem
from course_rag.core.models import utc_now
from course_rag.ingestion.readers import DocumentReader

# ---------------------------------------------------------------------------
# Dynamic update watcher
# ---------------------------------------------------------------------------


class DynamicUpdateWatcher:
    """Poll-based watcher for course material directories.

    It avoids external watchdog dependency. In a real deployment, this module
    can be replaced by OS file events or message queue events.
    """

    def __init__(
        self,
        rag: CourseRAGSystem,
        paths: Sequence[Path],
        interval_sec: float = 5.0,
        delete_missing: bool = True,
    ) -> None:
        self.rag = rag
        self.paths = list(paths)
        self.interval_sec = interval_sec
        self.delete_missing = delete_missing
        self._stop = threading.Event()
        self._events: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._snapshot: Dict[str, Tuple[float, int]] = {}

    def start(self) -> None:
        self._snapshot = self._scan()
        self.rag.index(self.paths, delete_missing=self.delete_missing)
        print("[watch] initial index complete")
        while not self._stop.is_set():
            time.sleep(self.interval_sec)
            current = self._scan()
            if current != self._snapshot:
                added = set(current) - set(self._snapshot)
                removed = set(self._snapshot) - set(current)
                changed = {
                    p
                    for p in set(current) & set(self._snapshot)
                    if current[p] != self._snapshot[p]
                }
                result = self.rag.index(self.paths, delete_missing=self.delete_missing)
                event = {
                    "added": sorted(added),
                    "removed": sorted(removed),
                    "changed": sorted(changed),
                    "index_result": result,
                    "time": utc_now(),
                }
                self._events.put(event)
                print("[watch] update detected:", json.dumps(event, ensure_ascii=False, indent=2))
                self._snapshot = current

    def stop(self) -> None:
        self._stop.set()

    def _scan(self) -> Dict[str, Tuple[float, int]]:
        reader = DocumentReader()
        exts = reader.SUPPORTED_EXTENSIONS
        result: Dict[str, Tuple[float, int]] = {}
        for path in self.paths:
            path = path.resolve()
            candidates = path.rglob("*") if path.is_dir() else [path]
            for child in candidates:
                if child.is_file() and child.suffix.lower() in exts:
                    stat = child.stat()
                    result[str(child)] = (stat.st_mtime, stat.st_size)
        return result
