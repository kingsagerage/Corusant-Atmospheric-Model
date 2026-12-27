"""Drive access in a disposable process; the solver never opens the FUSE mount.

Immutable ZIP bundles contain changed files and a complete file index. Unchanged
entries refer directly to older bundles, so restoration does not replay writes or
trust a mutable latest pointer. Legacy archives are imported, never modified.
"""
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
import hashlib
import json
import os
import re
import shutil
import sys
import uuid
import zipfile
import time

FORMAT = 'coruscant_drive_bundles_v3'
BUNDLE = re.compile(r'^(\d{8})_([0-9a-f]{64})\.zip$')
PROGRESS_PATH = None
PROGRESS = dict(files=0, bytes=0)
LAST_REPORT = 0.


def progress(phase, count=0, completed=False):
    global LAST_REPORT
    PROGRESS['bytes'] += count
    PROGRESS['files'] += int(completed)
    now = time.monotonic()
    if PROGRESS_PATH and (now-LAST_REPORT >= .5 or completed):
        write_json(PROGRESS_PATH, dict(phase=phase, monotonic=now, **PROGRESS))
        LAST_REPORT = now


def copy_file(source, destination):
    """Report completed blocks, not mere liveness. Never expose a partial file."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name+'.partial.'+uuid.uuid4().hex)
    h=hashlib.sha256()
    with source.open('rb') as src, pending.open('xb') as dst:
        while True:
            block=src.read(1024*1024)
            if not block: break
            dst.write(block)
            h.update(block)
            progress('Copying '+source.name, len(block))
    os.replace(pending,destination)
    progress('Copied '+source.name, completed=True)
    return h.hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
            progress('Verifying '+Path(path).name, len(chunk))
    return h.hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError('Unsafe bundle member: ' + name)
    if p.as_posix() != name:
        raise ValueError('Noncanonical bundle member')
    return name


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial.' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf8')
    os.replace(temporary, path)


def inventory(root):
    result = {}
    for p in sorted(Path(root).rglob('*')):
        if p.is_symlink():
            raise ValueError('Symlinks are not allowed in a checkpoint snapshot')
        if p.is_file() and '.partial.' not in p.name:
            result[p.relative_to(root).as_posix()] = sha(p)
    return result


def normalized(manifest, bundle):
    return {name: dict(item, bundle=item['bundle'] or bundle)
            for name, item in manifest['files'].items()}


def validate_manifest(manifest, campaign):
    if manifest['format'] != FORMAT or manifest['campaign'] != campaign:
        raise ValueError('Bundle belongs to another campaign or format')
    for name, item in manifest['files'].items():
        safe_name(name)
        if not re.fullmatch('[0-9a-f]{64}', item['sha256']):
            raise ValueError('Invalid member checksum')
        if item['bundle'] and not BUNDLE.fullmatch(item['bundle']):
            raise ValueError('Invalid referenced bundle')


def publish(request):
    local, remote = Path(request['local']), Path(request['remote'])
    receipt = Path(request['receipt'])
    old = json.loads(receipt.read_text())
    current = inventory(local)
    if current == {n: i['sha256'] for n, i in old['files'].items()}:
        return dict(changed=False, bundle=old.get('bundle'))
    generation = old['generation'] + 1
    entries, changed = {}, []
    for name, hashed in current.items():
        prior = old['files'].get(name)
        if prior and prior['sha256'] == hashed:
            entries[name] = prior
        else:
            entries[name] = dict(sha256=hashed, bundle='')
            changed.append(name)
    manifest = dict(format=FORMAT, campaign=request['campaign'], generation=generation, files=entries)
    validate_manifest(manifest, request['campaign'])
    outgoing = receipt.parent / ('outgoing_' + uuid.uuid4().hex + '.zip')
    # NPZ files are already compressed. Avoid recompressing large climate arrays.
    with zipfile.ZipFile(outgoing, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        z.writestr('manifest.json', json.dumps(manifest, sort_keys=True))
        for name in changed:
            z.write(local / name, 'data/' + name)
            progress('Bundling '+name, completed=True)
    hashed = sha(outgoing)
    name = f'{generation:08d}_{hashed}.zip'
    remote.mkdir(parents=True, exist_ok=True)
    # A second VM must not extend the same campaign concurrently.
    existing = list(remote.glob('*.zip'))
    newest = max((int(BUNDLE.fullmatch(p.name)[1]) for p in existing if BUNDLE.fullmatch(p.name)), default=0)
    if newest > old['generation']:
        raise RuntimeError('Drive has a newer bundle. Stop other campaign runtimes and rerun all cells.')
    pending = remote / (name + '.partial.' + uuid.uuid4().hex)
    copy_file(outgoing, pending)
    if sha(pending) != hashed:
        raise IOError('Drive upload checksum differs; previous bundles remain usable')
    os.replace(pending, remote / name)
    if sha(remote / name) != hashed:
        raise IOError('Published Drive bundle checksum differs')
    write_json(receipt, dict(campaign=request['campaign'], generation=generation, bundle=name, files=normalized(manifest, name)))
    outgoing.unlink()
    return dict(changed=True, bundle=name, files=len(changed), bytes=(remote / name).stat().st_size)


def restore(request):
    remote, local = Path(request['remote']), Path(request['local'])
    receipt = Path(request['receipt'])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    cache = receipt.parent / 'restore_cache'
    cache.mkdir(exist_ok=True)
    candidates = sorted((p for p in remote.glob('*.zip') if BUNDLE.fullmatch(p.name)), reverse=True)
    highest = max((int(BUNDLE.fullmatch(p.name)[1]) for p in candidates), default=0)
    rejected = []
    # Reuse a verified local mirror between status, GPU setup and run. Any local
    # change, missing file, or newer remote bundle takes the normal restore path.
    if candidates and receipt.exists() and local.exists():
        previous=json.loads(receipt.read_text())
        if (previous.get('campaign')==request['campaign'] and
                previous.get('bundle')==candidates[0].name and
                inventory(local)=={n:i['sha256'] for n,i in previous['files'].items()}):
            return dict(restored='verified local cache of '+candidates[0].name, rejected=[], files=len(previous['files']))

    def downloaded(name):
        match = BUNDLE.fullmatch(name)
        if not match:
            raise ValueError('Invalid bundle filename')
        dest = cache / name
        if not dest.exists() or sha(dest) != match[2]:
            copy_file(remote / name, dest)
        if sha(dest) != match[2]:
            raise IOError('Bundle checksum differs: ' + name)
        return dest

    for candidate in candidates:
        staging = receipt.parent / ('restore_' + uuid.uuid4().hex)
        staging.mkdir()
        try:
            with zipfile.ZipFile(downloaded(candidate.name)) as z:
                manifest = json.loads(z.read('manifest.json'))
            validate_manifest(manifest, request['campaign'])
            files = normalized(manifest, candidate.name)
            groups = {}
            for name, item in files.items():
                groups.setdefault(item['bundle'], []).append((name, item['sha256']))
            for bundle, items in groups.items():
                with zipfile.ZipFile(downloaded(bundle)) as z:
                    for name, expected in items:
                        destination = staging / name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with z.open('data/' + name) as src, destination.open('xb') as dst:
                            shutil.copyfileobj(src, dst)
                        if sha(destination) != expected:
                            raise IOError('Snapshot member checksum differs: ' + name)
                        progress('Restored '+name, completed=True)
            # Only replace our local scratch tree after a complete verified restore.
            if local.exists():
                local.rename(local.with_name(local.name + '.previous.' + uuid.uuid4().hex))
            staging.rename(local)
            write_json(receipt, dict(campaign=request['campaign'], generation=highest, bundle=candidate.name, files=files))
            return dict(restored=candidate.name, rejected=rejected, files=len(files))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            rejected.append(dict(bundle=candidate.name, error=str(error)))
    if candidates:
        raise IOError('No complete verified bundle can be restored; legacy data was not silently restarted. ' + str(rejected[:3]))
    # One-time migration. Skip temporary files and old streaming logs. The model
    # verifies the original checkpoint fingerprints/checksums after this copy.
    local.mkdir(parents=True, exist_ok=True)
    legacy = Path(request['legacy'])
    cache_path=receipt.parent/'migration_cache.json'
    try: copied=json.loads(cache_path.read_text())
    except (OSError,ValueError): copied={}
    expected={}
    # Reuse NPZ files from the interrupted V3 copy only when their hash matches
    # an already-copied, sealed original commit. Final Archive.load checks the
    # complete identity, state arrays and monthly history before computation.
    for record_path in local.glob('cases/*/commits/*.json'):
        try:
            record=json.loads(record_path.read_text()); seal=record.pop('seal')
            canonical=json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False)
            if hashlib.sha256(canonical.encode()).hexdigest()!=seal: continue
            case=record_path.parent.parent.relative_to(local).as_posix()
            expected[case+'/'+safe_name(record['checkpoint'])]=record['checkpoint_sha256']
            for item in record['months']:
                expected[case+'/'+safe_name(item['path'])]=item['sha256']
        except (OSError,ValueError,KeyError): continue
    active=set()

    def migrate(source):
        relative=source.relative_to(legacy).as_posix()
        active.add(relative)
        target=local/relative
        info=source.stat()
        signature=[info.st_size,info.st_mtime_ns]
        old=copied.get(relative)
        local_hash=sha(target) if target.is_file() else None
        cached=old and old['signature']==signature and old['sha256']==local_hash
        seeded=(relative in expected and local_hash==expected[relative] and target.stat().st_size==info.st_size)
        if cached or seeded:
            hashed=local_hash
            progress('Reused verified '+relative,completed=True)
        else:
            hashed=copy_file(source,target)
            if sha(target)!=hashed: raise IOError('Local migration checksum differs')
        copied[relative]=dict(signature=signature,sha256=hashed)
        write_json(cache_path,copied)

    for name in ('cases', 'qualification', 'runtime', 'documentation'):
        source = legacy / name
        if source.exists():
            for folder, dirs, names in os.walk(source):
                dirs.sort()
                progress('Listed '+str(Path(folder).relative_to(legacy)),completed=True)
                for filename in sorted(names):
                    if '.partial.' not in filename:
                        migrate(Path(folder)/filename)
    for name in ('selected_configuration.json', 'launcher_environment.json'):
        source = legacy / name
        if source.exists():
            migrate(source)
    # Exclude leftovers from a previous interrupted import without deleting them.
    for p in list(local.rglob('*')):
        if p.is_file() and p.relative_to(local).as_posix() not in active:
            destination=receipt.parent/'migration_excluded'/p.relative_to(local)
            destination.parent.mkdir(parents=True,exist_ok=True)
            os.replace(p,destination)
    write_json(receipt, dict(campaign=request['campaign'], generation=0, bundle=None, files={}))
    return dict(restored='legacy archive', rejected=[], files=len(inventory(local)))


@contextmanager
def io_lock(path):
    # An uninterruptible FUSE syscall can outlive SIGKILL. Its process keeps this
    # local OS lock, preventing a subsequent writer from racing it on recovery.
    import fcntl
    with Path(path).open('a+') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('A previous Drive operation is still stuck. Use a fresh Colab runtime.') from error
        yield


def main():
    global PROGRESS_PATH
    request = json.loads(Path(sys.argv[1]).read_text())
    PROGRESS_PATH=request.get('progress')
    with io_lock(request['io_lock']):
        result = {'restore': restore, 'publish': publish}[request['action']](request)
        write_json(request['response'], result)


if __name__ == '__main__':
    main()
