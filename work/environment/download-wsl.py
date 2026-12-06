"""Resume the official, hash-pinned WSL package using parallel HTTPS ranges."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parent
target = root / 'Microsoft.WSL_3.0.5.0_x64_ARM64.msixbundle'
url = 'https://github.com/microsoft/WSL/releases/download/3.0.5/Microsoft.WSL_3.0.5.0_x64_ARM64.msixbundle'
total = 712442507
expected = '98cb1219de93ceb8ec59ee136f7019f6f2078f23d61d04540e6db546a52b93a5'
prefix = target.stat().st_size if target.exists() else 0
if prefix > total:
    raise RuntimeError('Unexpected existing file size')
chunk = (total - prefix + 3) // 4
ranges = [(a, min(a + chunk, total) - 1) for a in range(prefix, total, chunk)] if chunk else []

def fetch(item):
    a, b = item
    part = root / f'wsl-{a}-{b}.part'
    subprocess.run(['curl.exe', '-L', '--fail', '--retry', '2', '--connect-timeout', '15',
                    '--max-time', '600', '--silent', '--show-error', '--range', f'{a}-{b}',
                    '--output', str(part), url], check=True)
    if part.stat().st_size != b - a + 1:
        raise RuntimeError('Server range length mismatch')
    print(f'Finished bytes {a}-{b}', flush=True)
    return part

print(f'Reusing {prefix} bytes; requesting {len(ranges)} ranges', flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    parts = list(pool.map(fetch, ranges))
assembled = root / 'wsl-assembled.tmp'
with assembled.open('wb') as dest:
    if prefix:
        with target.open('rb') as source:
            shutil.copyfileobj(source, dest, length=1024*1024)
    for part in parts:
        with part.open('rb') as source:
            shutil.copyfileobj(source, dest, length=1024*1024)
with assembled.open('rb') as source:
    digest = hashlib.file_digest(source, 'sha256').hexdigest()
if digest != expected or assembled.stat().st_size != total:
    raise RuntimeError(f'WSL hash verification failed: {digest}')
assembled.replace(target)
print('Official WSL package SHA-256 verified: ' + digest, flush=True)
