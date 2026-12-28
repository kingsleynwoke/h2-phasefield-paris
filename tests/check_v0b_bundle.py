"""Run from the repo root with NumPy and SciPy. Optional --full runs all SciPy cases."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--full", action="store_true")
args = parser.parse_args()
nb = json.loads((root / "notebooks/Paper01_V0b.ipynb").read_text())
source = "".join(next(c for c in nb["cells"] if c["cell_type"]=="code")["source"])
tree = ast.parse(source)
literal = next(n.value for n in tree.body if isinstance(n,ast.Assign)
               and getattr(n.targets[0],"id",None)=="HASHES")
manifest = ast.literal_eval(literal)
if len(manifest)!=len(literal.keys):
    raise ValueError("Duplicate source path in notebook")
if len(manifest)!=10 or not {"verification/run.py","verification/pin.py"} <= manifest.keys():
    raise ValueError("Incomplete V0b manifest")
with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    (work / "verification").mkdir()
    for path, digest in manifest.items():
        if Path(path).parent != Path("verification"):
            raise ValueError(path)
        data = (root/path).read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError("Mismatch with notebook source revision for "+path)
        (work/path).write_bytes(data)
    # No extra import paths from the checkout. This catches missing siblings.
    env = {k:v for k,v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-u", str(work/"verification/pin.py")]
    subprocess.run(cmd+["--help"],cwd=work,env=env,check=True)
    if args.full:
        subprocess.run(cmd+["attempt","reference"],cwd=work,env=env,check=True)
        result = json.loads((work/"attempt/reference.json").read_text())
        if result["state"]!="COMPLETE" or len(result["cases"])!=9 or len(result["additional"])!=2:
            raise RuntimeError("Reference did not finish")
        print("Reference summary",result["summary"],"additional",result["extra_ok"])
print("V0b packaging check passed")
