import json, os
import numpy as np
from PIL import Image

folder = "frames"
files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".jpg"))
n = len(files)

# Small grayscale thumbnails, normalized so brightness differences don't dominate
X = []
for f in files:
    im = Image.open(os.path.join(folder, f)).convert("L").resize((32, 32))
    v = np.asarray(im, dtype=np.float32).ravel()
    X.append((v - v.mean()) / (v.std() + 1e-6))
X = np.stack(X)

# Pairwise distances without building a huge 3D array
sq = (X ** 2).sum(1)
D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))

# Greedy nearest-neighbour chain
order, seen = [0], {0}
while len(order) < n:
    d = D[order[-1]].copy()
    d[list(seen)] = np.inf
    nxt = int(d.argmin())
    order.append(nxt)
    seen.add(nxt)

# Pick 192 frames spread evenly along the chain
picked = [order[round(k * (n - 1) / 191)] for k in range(192)]
print("const FRAME_FILES = " + json.dumps([f"frames/{files[i]}" for i in picked]) + ";")