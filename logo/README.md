# DeepRank-Ab logo

`deeprankab-logo.webp` (web portal) and `deeprankab-logo.png` are rendered from `deeprankab-logo.svg`.

- Antibody: `antibody.png`, cut from the proABC-2 logo (`haddocking/proabc-2`, `logo/logo.png`).
- Antigen: IL-1β (PDB 4I1B) surface, rendered with PyMOL: `pymol -cq antigen/render.py` (run in `antigen/`).
- Layout and interface graph: `python build.py .` writes `deeprankab-logo.svg` (needs numpy and Pillow);
  the antigen size, position and opacity are set on its first lines.
- Render the SVG at 1092×746 (e.g. with a browser) and convert with `cwebp -q 90`.
