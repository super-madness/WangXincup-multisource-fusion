"""Compare release CSV bytes and normalized line endings against Docker runs."""
import argparse
import hashlib
import json
from pathlib import Path


def hashes(path):
    raw=hashlib.sha256(); normalized=hashlib.sha256(); rows=0
    with path.open('rb') as f:
        for line in f:
            raw.update(line); normalized.update(line.replace(b'\r\n',b'\n')); rows+=1
    return {'sha256':raw.hexdigest(),'normalized_sha256':normalized.hexdigest(),'data_rows':max(0,rows-1)}


def compare(host,containers,output):
    names=('pulse_predictions.csv','object_track_links.csv')
    expected={n:hashes(host/n) for n in names}
    result={'comparison':'all CSV bytes after CRLF-to-LF normalization; no reordering or value coercion',
            'host':str(host),'host_files':expected,'containers':[]}
    for folder in containers:
        actual={n:hashes(folder/n) for n in names}
        equal=all(actual[n]['normalized_sha256']==expected[n]['normalized_sha256'] for n in names)
        result['containers'].append({'path':str(folder),'files':actual,'matches':equal})
        if not equal: raise ValueError(f'Container output differs: {folder}')
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('All host/container CSV values match.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',type=Path,required=True);p.add_argument('--containers',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();compare(a.host,a.containers,a.output)
