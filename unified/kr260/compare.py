"""Float vs KR260 images from the same noise: per-style numbers and a side-by-side picture.
python compare.py <deploy dir>"""

import sys

import numpy as np
from PIL import Image

d = sys.argv[1]
b, o = np.load(f"{d}/board.npz"), np.load(f"{d}/board_out.npz")["img"]
f, idx, rows = b["float_img"], b["idx"], [str(r) for r in b["rows"]]
style = np.array([rows[i].split("/")[0] for i in idx])
for s in dict.fromkeys(style):
    m = style == s
    e = np.abs(o[m] - f[m]).mean((1, 2, 3)) * 127.5
    # yardstick: how far apart two different float images of the same class are
    other = np.abs(f[m] - np.roll(f[m], 1, 0)).mean() * 127.5
    print(
        f"{s:10s} mean pixel difference {e.mean():5.1f}/255 (worst image {e.max():.1f}); two different images: {other:.1f}"
    )
pick = [
    r
    for r in rows
    if r.split("/")[1]
    in ("cat", "mug", "horse", "airplane", "car", "frog", "ship", "3", "8", "dress", "sandal", "shoe")
]
strip = lambda x: ((x + 1) * 127.5).round().clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1)
out = []
for r in pick:
    m = np.where(idx == rows.index(r))[0]
    out.append(
        np.concatenate(
            [
                np.concatenate(list(strip(f[m])), 1),
                np.full((32, 8, 3), 255, np.uint8),
                np.concatenate(list(strip(o[m])), 1),
            ],
            1,
        )
    )
im = Image.fromarray(np.concatenate(out))
im.resize((im.width * 2, im.height * 2), 0).save(f"{d}/compare.png")
print("left: float on the GPU, right: KR260. Rows:", pick)
