"""Bounded, checksummed transfer of analysis caches; never edits solver archives."""
from pathlib import Path
import json
import os
import sys
import uuid
sys.path.insert(0,str(Path(__file__).parent))
import colab_drive_io as io

def main():
    action,local,remote,response,progress=sys.argv[1:]
    io.PROGRESS_PATH=progress
    source,destination=(Path(remote),Path(local)) if action=='get' else (Path(local),Path(remote))
    if action not in ('get','put'): raise ValueError('Invalid report operation')
    if not source.is_file():
        if action=='put': raise FileNotFoundError(source)
        io.write_json(response,dict(found=False)); return
    expected=io.sha(source)
    if destination.is_file() and io.sha(destination)==expected:
        io.write_json(response,dict(found=True,changed=False,sha256=expected)); return
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_name(destination.name+'.partial.'+uuid.uuid4().hex)
    if io.copy_file(source,pending)!=expected or io.sha(pending)!=expected:
        raise IOError('Report transfer checksum mismatch')
    os.replace(pending,destination)
    if io.sha(destination)!=expected: raise IOError('Published report checksum mismatch')
    io.write_json(response,dict(found=True,changed=True,sha256=expected))

if __name__=='__main__': main()
