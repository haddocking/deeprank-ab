import base64, re, sys
import numpy as np
from PIL import Image
S = sys.argv[1]
AG_SIZE, AG_CX, AG_CY, AG_OPACITY = 138, 448, 112, 0.55   # antigen box (width), centre, opacity
K_AB, AB_X, AB_Y = 0.6, 14, 34                              # antibody scale and position

def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()

# antigen surface (PyMOL, 4I1B), cropped to its outline
ag = np.array(Image.open(f"{S}/antigen/antigen.png").convert("RGBA"))
ys, xs = np.nonzero(ag[:, :, 3] > 10)
ag = ag[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
Image.fromarray(ag).save(f"{S}/antigen/antigen_crop.png")
k_ag = AG_SIZE / ag.shape[1]
gw, gh = ag.shape[1] * k_ag, ag.shape[0] * k_ag
gx, gy = AG_CX - gw / 2, AG_CY - gh / 2

# residue nodes: spread inside the (eroded) outline, farthest-point sampling
mask = ag[:, :, 3] > 200
step = 12
for _ in range(6):  # erode so nodes stay well inside
    m = mask.copy()
    m[step:, :] &= mask[:-step, :]; m[:-step, :] &= mask[step:, :]
    m[:, step:] &= mask[:, :-step]; m[:, :-step] &= mask[:, step:]
    mask = m
py, px = np.nonzero(mask[::8, ::8]); pts = np.c_[px * 8, py * 8].astype(float)
nodes = [pts[np.argmin(pts[:, 0])]]                  # start at the side facing the antibody
for _ in range(6):
    d = np.min([np.hypot(*(pts - n).T) for n in nodes], axis=0)
    nodes.append(pts[np.argmax(d)])
O = [(gx + x * k_ag, gy + y * k_ag) for x, y in nodes]
edges = set()
for i, a in enumerate(O):
    near = sorted(range(len(O)), key=lambda j: np.hypot(a[0] - O[j][0], a[1] - O[j][1]))[1:3]
    edges |= {tuple(sorted((i, j))) for j in near}

# antibody (proABC-2 logo) and paratope nodes on the right Fab's variable domains
ab = Image.open(f"{S}/antibody.png")
aw, ah = ab.size[0] * K_AB, ab.size[1] * K_AB
crop_green = [(511, 75), (551, 89), (529, 120), (569, 131), (540, 162)]
G = [(AB_X + x * K_AB, AB_Y + y * K_AB) for x, y in crop_green]
g_edges = [(0, 1), (1, 3), (3, 4), (4, 2), (2, 0), (1, 2), (2, 3)]
left = sorted(range(len(O)), key=lambda i: O[i][0])[:4]
dashed = [(0, left[0]), (1, left[0]), (1, left[1]), (2, left[1]), (3, left[2]), (3, left[1]), (4, left[2]), (4, left[3])]

line = lambda a, b: "M%.1f %.1f L%.1f %.1f" % (*a, *b)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 546 373" width="546" height="373">
  <title>DeepRank-Ab</title>

  <!-- antibody: from the proABC-2 logo (space-filling; variable domains blue) -->
  <image x="{AB_X:.1f}" y="{AB_Y:.1f}" width="{aw:.1f}" height="{ah:.1f}" href="data:image/png;base64,{b64(f"{S}/antibody.png")}"/>

  <!-- interface graph (DeepRank-GNN-esm): antigen residues (orange), paratope residues (green) -->
  <g stroke="#555" stroke-width="1.3" fill="none">
    <path d="{' '.join(line(O[i], O[j]) for i, j in sorted(edges))}"/>
    <path d="{' '.join(line(G[i], G[j]) for i, j in g_edges)}"/>
  </g>
  <g stroke="#333" stroke-width="1.5" stroke-dasharray="4 3.5" fill="none">
    <path d="{' '.join(line(G[i], O[j]) for i, j in dashed)}"/>
  </g>
  <g fill="#f6a21d" stroke="#cf8410" stroke-width="1.4">
{chr(10).join('    <circle cx="%.1f" cy="%.1f" r="7"/>' % o for o in O)}
  </g>

  <!-- antigen: IL-1beta (PDB 4I1B) surface, transparent over its residue graph -->
  <image x="{gx:.1f}" y="{gy:.1f}" width="{gw:.1f}" height="{gh:.1f}" opacity="{AG_OPACITY}" href="data:image/png;base64,{b64(f"{S}/antigen/antigen_crop.png")}"/>

  <g fill="#2e9b30" stroke="#1d6b1f" stroke-width="1.4">
{chr(10).join('    <circle cx="%.1f" cy="%.1f" r="7"/>' % g for g in G)}
  </g>

  <!-- name, lettering as in the DeepRank-GNN-esm logo -->
  <text x="273" y="352" text-anchor="middle" font-family="Calibri, Carlito, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif" font-weight="700" font-size="58" fill="#000">DeepRank-<tspan fill="#5864ad">Ab</tspan></text>
</svg>
'''
open(f"{S}/deeprankab-logo.svg", "w").write(svg)
print("antibody x %.0f-%.0f y %.0f-%.0f; antigen x %.0f-%.0f y %.0f-%.0f" % (AB_X, AB_X + aw, AB_Y, AB_Y + ah, gx, gx + gw, gy, gy + gh))
