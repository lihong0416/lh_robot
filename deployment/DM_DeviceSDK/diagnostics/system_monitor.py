#!/usr/bin/env python3
"""Passive OS evidence only: never open CAN/serial or publish ROS commands."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from diag_common import Recorder, ROOT, SDK


def read(path, limit=8192):
    try:
        return Path(path).read_text(errors='replace')[:limit]
    except OSError as exc:
        return f'UNAVAILABLE: {exc}'


def command(argv):
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=3)
        return dict(returncode=result.returncode, stdout=result.stdout[:32000], stderr=result.stderr[:2000])
    except Exception as exc:
        return dict(error=repr(exc))


def manifest():
    paths = [SDK/'model.onnx', SDK/'Main/Huakai/build_newboard/robot_main',
             SDK/'Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib/zhishen_motor_usb/zhishen_motor_usb_node',
             SDK/'Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib/libzhishen_motor_usb_core.so']
    paths += list(SDK.glob('start_*.sh')) + list((SDK/'diagnostics').glob('*.py'))
    paths += list((SDK/'Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/share/zhishen_motor_usb/config').glob('*.yaml'))
    records = {}
    for path in paths:
        try:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()
            records[str(path)] = dict(sha256=digest, size=path.stat().st_size)
        except OSError as exc:
            records[str(path)] = dict(error=str(exc))
    return records


def processes():
    result = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            argv = (path/'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            # Exact executable/known deployment paths; do not gather unrelated commands.
            comm = (path/'comm').read_text().strip()
            if comm not in ('robot_main', 'joy_node', 'talker', 'listener', 'zhishen_motor_u') and not any(
                s in argv for s in ('zhishen_motor_usb_node', 'joy_startup_check', 'diagnostics/run_logged.py')):
                continue
            task_states = []
            for task in (path/'task').iterdir():
                task_states.append(dict(tid=task.name, stat=read(task/'stat', 1200), wchan=read(task/'wchan', 300)))
            result.append(dict(pid=int(path.name), argv=argv[:2000], stat=read(path/'stat'),
                          status=read(path/'status'), io=read(path/'io'), threads=task_states))
        except (OSError, ProcessLookupError):
            continue
    return result


def journal_reader(log, stop, holder):
    try:
        proc = subprocess.Popen(['journalctl', '-b', '-f', '-n', '100', '-o', 'json', '--no-pager'],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        holder.append(proc)
        keywords = ('usb', 'can', 'segfault', 'out of memory', 'oom', 'killed process', 'watchdog',
                    'thermal', 'voltage', 'under-voltage', 'clock', 'time jump', 'mmc', 'ext4', 'i/o error')
        for line in proc.stdout:
            if stop.is_set():
                break
            try:
                entry = json.loads(line)
            except ValueError:
                log.emit('JOURNAL_ACCESS', dict(text=line[:4000]), True)
                continue
            text = str(entry.get('MESSAGE', ''))
            if any(k in text.lower() for k in keywords):
                log.emit('SYSTEM_JOURNAL', {k: entry.get(k) for k in
                         ('MESSAGE', '__REALTIME_TIMESTAMP', '__MONOTONIC_TIMESTAMP', '_BOOT_ID',
                          '_TRANSPORT', 'PRIORITY', 'SYSLOG_IDENTIFIER', '_PID')}, True)
        log.emit('JOURNAL_READER_EXIT', dict(returncode=proc.poll()), True)
    except Exception as exc:
        log.emit('JOURNAL_UNAVAILABLE', dict(error=repr(exc)), True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    lock = open(args.root/'monitor.lock', 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    log = Recorder('system', args.root)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    log.emit('BOOT_CONTEXT', dict(uname=list(os.uname()), boot_id=log.boot, files=manifest(),
             cmdline=read('/proc/cmdline'), mounts=read('/proc/mounts', 24000)), True)
    holder = []
    reader = None
    if not args.once:
        reader = threading.Thread(target=journal_reader, args=(log, stop, holder), daemon=True)
        reader.start()
    previous = {}
    last_offset = time.time()-time.monotonic()
    last_hash_check = 0
    try:
        while not stop.is_set():
            data = processes()
            current = {p['pid']: p['argv'] for p in data}
            if current != previous:
                log.emit('PROCESS_SET_CHANGE', dict(before=previous, after=current), True)
                previous = current
            offset = time.time()-time.monotonic()
            if abs(offset-last_offset) > 0.5:
                log.emit('WALL_CLOCK_JUMP', dict(delta_s=offset-last_offset), True)
            last_offset = offset
            space = os.statvfs(args.root)
            log.emit('SYSTEM_SNAPSHOT', dict(processes=data, load=read('/proc/loadavg'),
                     memory=read('/proc/meminfo'), pressure_cpu=read('/proc/pressure/cpu'),
                     pressure_io=read('/proc/pressure/io'), space_bytes=space.f_bavail*space.f_frsize,
                     temperature={str(p): read(p) for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')},
                     can=command(['ip', '-j', '-details', '-statistics', 'link', 'show', 'type', 'can']),
                     usb={str(p): read(p) for p in Path('/sys/bus/usb/devices').glob('*/product')},
                     journal_reader_alive=reader.is_alive() if reader else None,
                     journal_returncodes=[p.poll() for p in holder],
                     dropped=log.dropped, io_errors=log.io_errors))
            if time.monotonic()-last_hash_check > 60:
                log.emit('FILES_MANIFEST', manifest())
                last_hash_check = time.monotonic()
            if args.once:
                break
            stop.wait(2)
    finally:
        stop.set()
        for proc in holder:
            if proc.poll() is None:
                proc.terminate()
        if reader:
            reader.join(timeout=2)
        log.close()


if __name__ == '__main__':
    main()
