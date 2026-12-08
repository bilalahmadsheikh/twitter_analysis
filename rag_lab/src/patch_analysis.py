"""Insert analysis markdown into the cells tagged in assemble.py.

usage: patch_analysis.py <notebook.ipynb> <out.ipynb> A|B
Only tagged placeholder cells are touched; outputs of executed notebooks are kept.
"""
import sys, nbformat

src, out, part = sys.argv[1:4]
if part == "A":
    from analysis_a import ANALYSIS_A as TEXT
else:
    from analysis_b import ANALYSIS_B as TEXT
nb = nbformat.read(src, 4)
done = set()
for c in nb.cells:
    t = c.metadata.get("tag")
    if t in TEXT:
        c.source = TEXT[t]; done.add(t)
missing = {c.metadata["tag"] for c in nb.cells if c.metadata.get("tag")} - done
left = [c.source[:40] for c in nb.cells if "[[" in c.source and c.cell_type == "markdown"]
print("patched:", sorted(done), "| tags without text:", sorted(missing), "| placeholders left:", left)
nbformat.write(nb, out)
