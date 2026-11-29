"""Restore the two recorded asset archives without overwriting source or local edits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def file_crc32(path):
    value = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value = zlib.crc32(chunk, value)
    return f'{value:08x}'


def destination_path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    target = root.joinpath(*relative.parts)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Archive path escapes the selected repository: {name}')
    return target


def download(item, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.partial')
    print(f'Downloading {item["name"]} ({item["bytes"]:,} bytes)', flush=True)
    request = urllib.request.Request(item['url'], headers={'User-Agent': 'Real2Worlds2Real-asset-restore'})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if partial.stat().st_size != item['bytes'] or sha256(partial) != item['sha256']:
        raise ValueError(f'Download checksum mismatch: {partial}')
    partial.replace(target)


def inspect_archives(manifest, directory):
    packages = {}
    for item in manifest['archives']:
        path = directory / item['name']
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Use --download or place both original ZIPs in --archive-dir.')
        if path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
            raise ValueError(f'Archive checksum mismatch: {path}')
        with zipfile.ZipFile(path) as package:
            members = package.infolist()
            if len({member.filename for member in members}) != len(members):
                raise ValueError(f'Duplicate archive members: {path}')
            for record in manifest['runtime_files']:
                if record['archive'] != item['name']:
                    continue
                member = package.getinfo(record['member'])
                if stat.S_ISLNK(member.external_attr >> 16) or member.is_dir():
                    raise ValueError(f'Expected a regular file: {record["member"]}')
                if member.file_size != record['bytes'] or f'{member.CRC:08x}' != record['crc32']:
                    raise ValueError(f'Unexpected archive member: {record["member"]}')
        packages[item['name']] = path
        print('Verified SHA-256: ' + item['name'], flush=True)
    return packages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, default=ROOT / '.downloads', help='Folder containing both original asset ZIPs.')
    parser.add_argument('--root', type=Path, default=ROOT, help='Restore runtime inputs into this checkout root.')
    parser.add_argument('--download', action='store_true', help='Download missing archives from this repository Release.')
    parser.add_argument('--check', action='store_true', help='Verify archives and check destination conflicts without extracting.')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'ASSET_MANIFEST.json').read_text(encoding='utf-8'))
    args.root = args.root.resolve()
    args.archive_dir = args.archive_dir.resolve()
    if args.download:
        for item in manifest['archives']:
            target = args.archive_dir / item['name']
            if not target.exists():
                download(item, target)
    packages = inspect_archives(manifest, args.archive_dir)
    pending = []
    skipped = 0
    for record in manifest['runtime_files']:
        target = destination_path(args.root, record['file'])
        if target.exists():
            if not target.is_file() or target.stat().st_size != record['bytes'] or file_crc32(target) != record['crc32']:
                raise FileExistsError(f'Refusing to overwrite a different existing file: {target}')
            skipped += 1
        else:
            partial = target.with_name(target.name + '.restoring')
            if partial.exists():
                raise FileExistsError(
                    f'An interrupted extraction left this temporary file: {partial}. '
                    'Move it aside or remove that single temporary file before retrying.')
            pending.append(record)
    if args.check:
        print(json.dumps({'archives_verified': len(packages), 'existing_matching_files': skipped,
                          'files_to_restore': len(pending), 'files_written': 0}))
        return
    restored = 0
    for name, archive in packages.items():
        with zipfile.ZipFile(archive) as package:
            for record in pending:
                if record['archive'] != name:
                    continue
                target = destination_path(args.root, record['file'])
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise FileExistsError(f'Destination appeared during restoration: {target}')
                partial = target.with_name(target.name + '.restoring')
                created = False
                try:
                    with package.open(record['member']) as source, partial.open('xb') as output:
                        created = True
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    if partial.stat().st_size != record['bytes'] or file_crc32(partial) != record['crc32']:
                        raise ValueError(f'Extracted file checksum mismatch: {partial}')
                    # Hard-linking fails if another process created the destination;
                    # it never replaces an existing file. Both paths share a folder.
                    os.link(partial, target)
                finally:
                    if created:
                        partial.unlink(missing_ok=True)
                restored += 1
    print(json.dumps({'restored_files': restored, 'existing_matching_files': skipped,
                      'root': str(args.root), 'source_files_overwritten': 0}))


if __name__ == '__main__':
    main()
