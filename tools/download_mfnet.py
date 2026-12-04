"""python download_mfnet.py LIST_DIR OUT      fetch MFNet files one by one from the official Google Drive folder.
LIST_DIR holds images.html and labels.html (saved folder listings) and optionally extra_images.tsv / extra_labels.tsv
(name, id, resource key). Files that are already there are skipped, every PNG is checked before it is kept."""
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

src, out = sys.argv[1:3]
jobs = []
for d in ('images', 'labels'):
    os.makedirs(os.path.join(out, d), exist_ok=True)
    h = open(os.path.join(src, d + '.html'), encoding='utf8').read()
    f = re.findall(r'file/d/([\w-]+)/view\?([^"]*)".*?flip-entry-title">([^<]+\.png)<', h, re.S)
    rows = [(n, i, (re.search(r'resourcekey=([\w-]+)', q) or [0, ''])[1]) for i, q, n in f]
    x = os.path.join(src, 'extra_%s.tsv' % d)
    if os.path.exists(x):
        rows += [tuple(r.rstrip('\n').split('\t')) for r in open(x) if r.strip()]
    for n, i, k in rows:
        p = os.path.join(out, d, n)
        if re.fullmatch(r'\d{5}[DN]\.png', n) and not os.path.exists(p):
            jobs.append((p, i, k))


def get(j):
    p, i, k = j
    for t in range(4):
        try:
            b = urllib.request.urlopen('https://drive.usercontent.google.com/download?id=%s&export=download&resourcekey=%s&confirm=t' % (i, k), timeout=60).read()
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
            if im is not None and im.shape[:2] == (480, 640):
                open(p, 'wb').write(b)
                return 1
            err = 'not a 640x480 png: %r' % b[:60]
        except Exception as e:
            err = repr(e)
        time.sleep(5 * 2 ** t)
    print('FAILED', os.path.basename(os.path.dirname(p)), os.path.basename(p), err, flush=True)
    return 0


print(len(jobs), 'files to fetch', flush=True)
with ThreadPoolExecutor(4) as ex:
    ok = 0
    for n, r in enumerate(ex.map(get, jobs), 1):
        ok += r
        if n % 200 == 0:
            print(n, 'done', ok, 'ok', flush=True)
print('ok %d of %d' % (ok, len(jobs)))
