"""Fetch the original Stanford tables into the private staging area."""
import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REV = "7b1315473e42f10f7bb3f478bc501ca33e92ede7"
ROOT = Path.home() / "agentic-relational-study/setup"
archive = ROOT / "archive"
archive.mkdir(mode=0o700, exist_ok=True)
tasks = {(r["dataset"],r["task"]) for r in csv.DictReader(open(ROOT/"upstream/baseline_results/results.csv")) if r["model"]=="constant-global" and r["seed"]=="0"}
assert len(tasks)==21
names={d for d,t in tasks}
items=json.load(urlopen(f"https://huggingface.co/api/datasets/stanford-star/relbench-v1/tree/{REV}?recursive=true", timeout=30))
def fetch(ent):
    p=Path(ent["path"])
    if p.parts[0] not in names or p.suffix not in (".yaml",".parquet"):
        return
    if len(p.parts)>2 and p.parts[1]=="tasks" and (p.parts[0],p.parts[2]) not in tasks:
        return
    dst=archive/p
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(dst.suffix+".part")
    if not dst.exists():
        subprocess.run(["curl","-q","-fsSL","--retry","4","--retry-all-errors","--connect-timeout","20","--max-time","1200","-o",str(tmp),f"https://huggingface.co/datasets/stanford-star/relbench-v1/resolve/{REV}/{p}"],check=True)
    src=dst if dst.exists() else tmp
    assert src.stat().st_size==ent["size"],p
    with src.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if "lfs" in ent:
        assert digest==ent["lfs"]["oid"],p
    else:
        assert hashlib.sha1(f"blob {ent['size']}\0".encode()+src.read_bytes()).hexdigest()==ent["oid"],p
    if src==tmp:tmp.replace(dst)
    print(p,ent["size"],flush=True)
    return str(p),digest
with ThreadPoolExecutor(6) as pool:
    records=dict(x for x in pool.map(fetch,sorted(items,key=lambda i:-i.get("size",0))) if x)
(ROOT/"archive.json").write_text(json.dumps(records,indent=2))
print("Verified",len(records))

