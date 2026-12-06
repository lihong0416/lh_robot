#!/usr/bin/env python3
"""Bounded, background, durable diagnostic recorder. No actuator access."""
import json
import os
from pathlib import Path
import queue
import threading
import time

ROOT = Path('/home/orangepi/Desktop/DM_DeviceSDK/diagnostics/logs')
SDK = Path('/home/orangepi/Desktop/DM_DeviceSDK')


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Recorder:
    def __init__(self, component, root=ROOT):
        self.component = component
        self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        self.path = Path(root) / self.boot / f'{component}_{os.getpid()}_{time.monotonic_ns()}'
        self.path.mkdir(parents=True, exist_ok=False)
        sync_dir(self.path.parent.parent)
        sync_dir(self.path.parent)
        self.q = queue.Queue(maxsize=1024)
        self.dropped = self.io_errors = self.seq = 0
        self.done = threading.Event()
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()
        self.emit('RECORDER_START', {'schema': 1, 'boot_id': self.boot}, True)

    def emit(self, event, data=None, urgent=False):
        self.seq += 1
        record = dict(wall_s=time.time(), mono_s=time.monotonic(), seq=self.seq,
                      pid=os.getpid(), component=self.component, event=event, data=data or {})
        try:
            self.q.put_nowait((record, urgent))
        except queue.Full:
            self.dropped += 1

    def close(self):
        self.emit('RECORDER_STOP', {'dropped': self.dropped, 'io_errors': self.io_errors}, True)
        self.done.set()
        self.worker.join(timeout=5)

    def _run(self):
        stream = None
        total = size = segment = 0
        last_sync = last_space = 0
        space_ok = True
        warned = False
        try:
            while not self.done.is_set() or not self.q.empty():
                try:
                    record, urgent = self.q.get(timeout=0.1)
                except queue.Empty:
                    record, urgent = None, False
                t = time.monotonic()
                if t-last_space > 2:
                    st = os.statvfs(self.path)
                    space_ok = st.f_bavail * st.f_frsize > 512*1024**2
                    last_space = t
                if record is not None:
                    if not space_ok or total > 8*1024**3:
                        self.dropped += 1
                        self.io_errors += 1
                        if not warned:
                            warned = True
                            os.write(2, b'[HY diagnostics] disk free space/session quota: records dropping; control unchanged.\n')
                        continue
                    if stream is None or size > 16*1024**2:
                        if stream:
                            os.fdatasync(stream.fileno())
                            stream.close()
                        stream = open(self.path/f'events_{segment}.jsonl', 'xb', buffering=0)
                        sync_dir(self.path)
                        segment += 1
                        size = 0
                    payload = (json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n').encode()
                    view = memoryview(payload)
                    while view:
                        count = stream.write(view)
                        if not count:
                            raise OSError('short/zero diagnostic write')
                        view = view[count:]
                    size += len(payload)
                    total += len(payload)
                if stream and (t-last_sync >= 1 or urgent and t-last_sync >= 0.2):
                    os.fdatasync(stream.fileno())
                    last_sync = t
        except Exception as exc:
            self.io_errors += 1
            # Stop diagnostics only. Do not restart or manipulate control processes.
            try:
                os.write(2, f'[HY diagnostics] recorder error: {exc}\n'.encode())
            except OSError:
                pass
        finally:
            if stream:
                try:
                    os.fdatasync(stream.fileno())
                except OSError:
                    self.io_errors += 1
                stream.close()
