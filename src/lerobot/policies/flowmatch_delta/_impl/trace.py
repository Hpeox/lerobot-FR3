"""Bounded nonblocking trace writer; incomplete recordings are explicitly marked."""

import json
import queue
import threading

import numpy as np

from .io import new_directory, write_json


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serializable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serializable(v) for v in value]
    return value


class TraceWriter:
    def __init__(self, output, max_events=32):
        self.output = new_directory(output)
        self.queue = queue.Queue(maxsize=max_events)
        self.dropped, self.error, self.closed = 0, None, False
        self.thread = threading.Thread(target=self._run, name="fr3delta-trace", daemon=True)
        self.thread.start()

    def emit(self, kind, **values):
        if self.closed:
            return
        try:
            self.queue.put_nowait({"kind": kind, **values})
        except queue.Full:
            self.dropped += 1

    def _run(self):
        try:
            with (self.output / "events.jsonl").open("x", encoding="utf-8") as stream:
                index = 0
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    if "arrays" in item:
                        arrays = item.pop("arrays")
                        filename = f"block_{index:07d}.npz"
                        np.savez_compressed(self.output / filename, **arrays)
                        item["array_file"] = filename
                        index += 1
                    stream.write(
                        json.dumps(serializable(item), ensure_ascii=False, allow_nan=False) + "\n"
                    )
        except BaseException as exc:
            self.error = repr(exc)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.thread.is_alive():
            try:
                self.queue.put(None, timeout=2)
            except queue.Full:
                self.error = self.error or "Trace shutdown queue remained full"
            self.thread.join(10)
        write_json(
            self.output / "manifest.json",
            {
                "complete": not self.error and self.dropped == 0 and not self.thread.is_alive(),
                "dropped": self.dropped,
                "error": self.error,
                "command_send_ack": "local transport only, not physical arrival",
            },
        )
