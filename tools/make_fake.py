"""Tiny fake data in the MFNet layout, only to check that the code runs. Its scores mean nothing."""
import os
import sys
import cv2
import numpy as np

root, g = sys.argv[1], np.random.RandomState(0)
for d in ('images', 'labels'):
    os.makedirs(os.path.join(root, d), exist_ok=True)
for sp, n in (('train', 24), ('val', 6), ('test', 8)):
    names = []
    for i in range(n):
        night = i % 2
        im = g.randint(20, 60, (480, 640, 4)).astype(np.uint8)
        lab = np.zeros((480, 640), np.uint8)
        for c in (1, 2, 3):
            x, y, w, h = g.randint(20, 450), g.randint(20, 300), g.randint(50, 160), g.randint(50, 150)
            m = np.zeros((480, 640), np.uint8)
            cv2.ellipse(m, (x + w // 2, y + h // 2), (w // 2, h // 2), 0, 0, 360, 1, -1)
            lab[m > 0] = c
            im[m > 0, :3] = im[m > 0, :3] + (10 if night else 50 * c)
            im[m > 0, 3] = 200
        name = '%s%03d%s' % (sp, i, 'N' if night else 'D')
        cv2.imwrite(os.path.join(root, 'images', name + '.png'), im)
        cv2.imwrite(os.path.join(root, 'labels', name + '.png'), lab)
        names.append(name)
    with open(os.path.join(root, sp + '.txt'), 'w') as f:
        f.write('\n'.join(names))
