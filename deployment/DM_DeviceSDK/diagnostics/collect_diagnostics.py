#!/usr/bin/env python3
"""Archive existing evidence only. Never stop, start, enable, or transmit."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import time
from diag_common import ROOT, SDK, sync_dir
from system_monitor import manifest, command

parser = argparse.ArgumentParser()
parser.add_argument('--boot', default='all', help='all, current, or exact boot UUID')
parser.add_argument('--output-dir', type=Path, default=Path('/home/orangepi/Downloads'))
args = parser.parse_args()
boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
selected = boot if args.boot == 'current' else args.boot
if selected != 'all' and ('/' in selected or not (ROOT/selected).is_dir()):
    raise SystemExit('Unknown boot directory; no files changed.')
args.output_dir.mkdir(parents=True, exist_ok=True)
target = args.output_dir/f'hy_diagnostics_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.tar.gz'
paths = [ROOT] if selected == 'all' else [ROOT/selected]
paths += [SDK/'node_frequency_log.csv', SDK/'diagnostics/README.txt', SDK/'diagnostics/install_receipt.json']
paths += list(SDK.glob('start_*.sh'))
estimated = 0
for path in paths:
    if path.is_dir():
        estimated += sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink())
    elif path.exists():
        estimated += path.stat().st_size
space = os.statvfs(args.output_dir)
if estimated*1.02 + 512*1024**2 >= space.f_bavail*space.f_frsize:
    raise SystemExit('Insufficient free space to safely archive; select --boot current or another output directory.')
metadata = dict(boot_id=boot, wall_s=time.time(), mono_s=time.monotonic(), files=manifest(),
               kernel=command(['uname', '-a']), can=command(['ip', '-details', '-statistics', 'link', 'show', 'type', 'can']),
               note='Live files may change during archive; final JSONL line may be partial after power loss.')
with target.open('xb') as output:
    with tarfile.open(fileobj=output, mode='w:gz', dereference=False) as archive:
        payload = json.dumps(metadata, ensure_ascii=False, indent=2).encode()
        info = tarfile.TarInfo('collection_context.json')
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        for path in paths:
            if path.exists():
                archive.add(path, arcname=str(path).lstrip('/'))
    output.flush()
    os.fsync(output.fileno())
sync_dir(target.parent)
digest = hashlib.sha256()
with target.open('rb') as stream:
    for data in iter(lambda: stream.read(1024*1024), b''):
        digest.update(data)
print(target)
print('sha256:', digest.hexdigest())
