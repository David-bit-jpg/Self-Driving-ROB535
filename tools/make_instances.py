"""python make_instances.py MFNET_ROOT    per-object polygons of anno_json -> instances.json, for the images where they agree with the label.
Files 001-005 carry no image number: their 212 entries are images 00055-00266 in order."""
import glob, json, os, re, sys
import cv2
import numpy as np

R, ID, out, n_bad = sys.argv[1], dict(car=1, person=2, bike=3), {}, 0
todo, k = [], 55
for f in sorted(glob.glob(R + '/anno_json/*.json')):
    for a in json.load(open(f)):
        n = os.path.basename(a['filename'])[:-4]
        if re.match(r'00[1-5]\.json', os.path.basename(f)):
            n, k = '%05dD' % k, k + 1
        if re.fullmatch(r'\d{5}[DN]', n):
            todo.append((n, a))
for n, a in todo:
    p = R + '/labels/%s.png' % n
    if n in out or not os.path.exists(p):
        continue
    lab = cv2.imread(p, -1)
    lab, draw, o = np.where(lab < 4, lab, 0), np.zeros((480, 640), np.uint8), []
    for x in a['annotations']:
        if x['class'] in ID:
            q = np.round(np.array([[float(v) for v in x[c].split(';')] for c in ('xn', 'yn')]).T).astype(np.int32)
            cv2.fillPoly(draw, [q], ID[x['class']])
            o.append([ID[x['class']], q.tolist()])
    u = ((draw > 0) | (lab > 0)).sum()
    if not u or ((draw == lab) & (lab > 0)).sum() / u >= .8:
        out[n] = o
    else:
        n_bad += 1
json.dump(out, open(R + '/instances.json', 'w'))
print(len(out), 'images with polygons,', n_bad, 'disagree with the label and keep connected components')
