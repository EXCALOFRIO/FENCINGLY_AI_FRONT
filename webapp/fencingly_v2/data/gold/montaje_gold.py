"""Montaje para anotacion humana: N clips x 5 frames (t = -1.5, -0.8, -0.4, -0.15, 0.0 s respecto al tocado), SIN esqueletos,
recortado a la banda de pista (0.12H-0.88H) para ver manos y pies. Uso: python montaje_gold.py <lote.csv> <fila_ini> <fila_fin> <out.jpg>"""
import sys, os
sys.path.insert(0, r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\repo")
import numpy as np, pandas as pd, cv2
from fencingly_v2 import video as V

csv, i0, i1, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
df = pd.read_csv(csv).iloc[i0:i1]
offsets_s = [-1.5, -0.8, -0.4, -0.15, 0.0]
tile_w = 1600 // len(offsets_s); rows = []
for _, r in df.iterrows():
    clip = V.Clip(r.video); fps = clip.fps; ft = int(round(float(r.t_touch_s) * fps))
    tiles = []
    for off in offsets_s:
        fa = max(0, ft + int(round(off * fps)))
        try:
            _, frs = clip.read_all(fa, fa + 1); fr = frs[0]
        except Exception:
            fr = np.zeros((360, 640, 3), np.uint8)
        H, Wd = fr.shape[:2]
        fr = fr[int(0.12 * H):int(0.88 * H)]
        h = int(tile_w * fr.shape[0] / fr.shape[1]); fr = cv2.resize(fr, (tile_w, h))
        cv2.putText(fr, f"{off:+.2f}s", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        tiles.append(fr)
    strip = np.hstack(tiles)
    head = np.zeros((28, strip.shape[1], 3), np.uint8)
    cv2.putText(head, f"{r.clip_id} | {r.tournament_id} | touch={r.touch} (puntua {'L' if r.touch == 'left' else 'R'}) | luces={int(r.n_valid_lights)} dt={r.dt_ms} | L={r.get('fotl_name', '')} R={r.get('fotr_name', '')}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    rows.append(np.vstack([head, strip]))
grid = np.vstack(rows)
cv2.imwrite(out, grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
print(out, grid.shape)
