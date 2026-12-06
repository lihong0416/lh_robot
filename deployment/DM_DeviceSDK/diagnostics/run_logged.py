#!/usr/bin/env python3
"""Capture launcher/child output and exit status; never auto-restart children."""
import argparse
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
from diag_common import Recorder, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--component', required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--no-monitor', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('command required')
    # A logging initialization failure is shown explicitly, not silently bypassed.
    log = Recorder(args.component, args.root)
    log.emit('LAUNCH', dict(argv=command, cwd=os.getcwd(), env={k: os.environ.get(k) for k in
             ('ROS_DISTRO', 'ROS_DOMAIN_ID', 'ROS_LOCALHOST_ONLY', 'RMW_IMPLEMENTATION')}), True)
    if not args.no_monitor:
        subprocess.Popen(['/usr/bin/python3', str(Path(__file__).with_name('system_monitor.py'))],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, close_fds=True)
    pending_signals = []
    child = None
    display_fd = None

    def forward(sig, _frame):
        pending_signals.append(sig)
        if child is not None:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, forward)
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 stdin=None, start_new_session=True, close_fds=True)
        log.emit('CHILD_START', dict(pid=child.pid), True)
        for sig in pending_signals:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass
        selector = selectors.DefaultSelector()
        for stream, name in ((child.stdout, 'stdout'), (child.stderr, 'stderr')):
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        buffers = {'stdout': b'', 'stderr': b''}
        # Best-effort display must not stop pipe draining when a terminal is slow.
        try:
            display_fd = os.open('/proc/self/fd/1', os.O_WRONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except OSError:
            display_fd = None
        display_dropped = 0
        last_health = time.monotonic()
        exit_seen = None
        while selector.get_map():
            for key, _ in selector.select(0.2):
                chunk = os.read(key.fileobj.fileno(), 16384)
                name = key.data
                if not chunk:
                    if buffers[name]:
                        log.emit('OUTPUT', dict(stream=name, text=buffers[name].decode(errors='replace')))
                        buffers[name] = b''
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
                    continue
                try:
                    count = os.write(display_fd, chunk) if display_fd is not None else 0
                    display_dropped += len(chunk)-count
                except (BlockingIOError, OSError):
                    display_dropped += len(chunk)
                buffers[name] += chunk
                while b'\n' in buffers[name] or len(buffers[name]) >= 8192:
                    end = buffers[name].find(b'\n')
                    size = min(end+1 if end >= 0 else 8192, 8192)
                    line, buffers[name] = buffers[name][:size], buffers[name][size:]
                    text = line.decode(errors='replace').rstrip('\n')
                    log.emit('OUTPUT', dict(stream=name, text=text),
                             any(s in text.lower() for s in ('error', 'fatal', 'exception', 'shutdown')))
            while pending_signals:
                log.emit('SIGNAL_FORWARDED', dict(signal=pending_signals.pop(0)), True)
            if time.monotonic()-last_health >= 5:
                log.emit('WRAPPER_HEALTH', dict(child_pid=child.pid, dropped=log.dropped,
                         io_errors=log.io_errors, display_dropped_bytes=display_dropped))
                last_health = time.monotonic()
            if child.poll() is not None:
                if exit_seen is None:
                    exit_seen = time.monotonic()
                    log.emit('CHILD_EXIT', dict(pid=child.pid, returncode=child.returncode,
                             signal=-child.returncode if child.returncode < 0 else 0), True)
                if time.monotonic()-exit_seen > 2:
                    # A surviving descendant may retain a pipe. Record, do not kill it.
                    log.emit('DESCENDANT_PIPE_STILL_OPEN', dict(pid=child.pid), True)
                    break
        rc = child.wait()
        if exit_seen is None:
            log.emit('CHILD_EXIT', dict(pid=child.pid, returncode=rc, signal=-rc if rc < 0 else 0), True)
        return rc if rc >= 0 else 128-rc
    except Exception as exc:
        log.emit('WRAPPER_EXCEPTION', dict(error=repr(exc), child_pid=child.pid if child else None), True)
        raise
    finally:
        if display_fd is not None:
            os.close(display_fd)
        log.close()


if __name__ == '__main__':
    sys.exit(main())
