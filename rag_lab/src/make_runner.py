"""Wrap a lab notebook in a tiny runner notebook that executes it with nbconvert on Kaggle and saves the EXECUTED copy to /kaggle/working."""
import sys, base64, json, nbformat as nbf
src, out_nb, runner_path = sys.argv[1:4]
b64 = base64.b64encode(open(src, "rb").read()).decode()
cell = f'''import base64, subprocess, sys, os, json
LAB = "/tmp/lab.ipynb"
open(LAB, "wb").write(base64.b64decode("{b64}"))
cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", LAB, "--allow-errors",
       "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
       "--output-dir", "/kaggle/working", "--output", "{out_nb}"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="")
print("nbconvert exit code:", p.wait())
nb = json.load(open("/kaggle/working/{out_nb}"))
errs = [(i, o.get("ename"), o.get("evalue")) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("cells with errors:", errs or "none")
'''
nb = nbf.v4.new_notebook(); nb.cells = [nbf.v4.new_code_cell(cell)]
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nbf.write(nb, runner_path)
