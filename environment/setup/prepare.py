"""Private data preparation. No development worker mounts this directory."""
import base64
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
import pyarrow.parquet as pq
import yaml
from fastparquet import update_file_custom_metadata
from relarena.checksums.checksum import CHECKSUMS_PATH,_label_checksums,_db_checksums
from relarena.dataset import RelBenchDatasetTask
from relarena_core.fingerprints import database_checksum
from relbench.tasks import get_task
from relbench.base import Database,Table

root=Path(__file__).resolve().parent
cache=Path(os.environ["RELBENCH_CACHE_DIR"])
assert cache==root/"original"
dev=root.parent/"kits/models-v1/input/relbench"
reference=json.loads(CHECKSUMS_PATH.read_text())
assert len(reference)==21
archive=json.loads((root/"archive.json").read_text())

def restore(path,key,clock,fkeys):
    src=root/"archive"/path
    dst=cache/path
    assert path in archive
    if dst.exists(): return
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_suffix(".partial")
    shutil.copyfile(src,tmp)
    schema=pq.read_schema(tmp)
    metadata=dict(pkey_col=key,time_col=clock,fkey_col_to_pkey_table=fkeys)
    extra={k.encode():json.dumps(v).encode() for k,v in metadata.items()}
    new=schema.with_metadata({**(schema.metadata or {}),**extra})
    extra[b"ARROW:schema"]=base64.b64encode(new.serialize().to_pybytes())
    update_file_custom_metadata(str(tmp),extra)
    with tmp.open("r+b") as f:
        offset=max(4,tmp.stat().st_size-2**20)
        f.seek(offset)
        idx=f.read().rfind(b"PAR1")
        assert idx>=0
        f.truncate(offset+idx+4)
    assert all(pq.read_schema(tmp).metadata[k]==v for k,v in extra.items() if k!=b"ARROW:schema")
    tmp.replace(dst)

def prepare(ds):
    keys=[key for key in reference if key.startswith(ds+"/")]
    assert keys
    manifest=yaml.safe_load((root/"archive"/ds/"manifest.yaml").read_text())
    for name,item in manifest["tables"].items():
        restore(f"{ds}/db/{name}.parquet",item["pkey"],item["time_col"],item["fkeys"])
    report={}
    for i,key in enumerate(keys):
        _,name=key.split("/")
        task=get_task(ds,name,download=False)
        # Match the foreign-key metadata in RelBench 2.1.2's original Avito tables.
        fk="entity_table" if ds=="rel-avito" else task.entity_table
        for split in ("train","val","test"):
            restore(f"{ds}/tasks/{name}/{split}.parquet",None,task.time_col,{task.entity_col:fk})
        source=RelBenchDatasetTask(ds,name,download=False)
        if i==0:
            checks=_db_checksums(source)
            print(ds, checks,flush=True)
            assert all(v==reference[key][k] for k,v in checks.items()),ds
            db=source.outer_split().db_state
            for table,values in db.table_dict.items():
                if values.time_col:
                    assert (values.df[values.time_col]<=task.dataset.test_timestamp).all()
                values.save(str(dev/ds/"db"/(table+".parquet")))
            assert int(database_checksum(Database.load(str(dev/ds/"db"))))==checks["outer_db"]
        actual={**checks,**_label_checksums(source)}
        mismatches=[k for k in actual if actual[k]!=reference[key][k]]
        print(key,"mismatches",mismatches,flush=True)
        for split,values in [("train",source.inner_split().train_table),("val",source.inner_split().eval_table)]:
            out=dev/ds/"tasks"/name/(split+".parquet")
            values.save(str(out))
            assert Table.load(str(out)).df.equals(values.df.reset_index(drop=True))
        masked=source.outer_split().eval_table
        assert set(masked.df)=={task.time_col,task.entity_col}
        out=root/"queries"/ds/(name+".parquet")
        out.parent.mkdir(exist_ok=True,parents=True)
        masked.df.to_parquet(out,index=False)
        primary=next(m.__name__ for m in task.metrics if m.__name__ in ("mae","roc_auc"))
        report[key]=dict(checks=actual,differences=mismatches,queries=len(masked.df),metric=primary)
    paths=sorted((dev/ds).rglob("*.parquet"))
    assert len(paths)==len(manifest["tables"])+2*len(keys)
    checksums={str(p.relative_to(dev)):hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for p in paths}
    (root/(ds+".json")).write_text(json.dumps(dict(tasks=report,files=checksums),indent=2))

if __name__=="__main__":
    prepare(sys.argv[1])

