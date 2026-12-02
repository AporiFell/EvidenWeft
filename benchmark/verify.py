"""Check receipt integrity, repeated results and independent nomination dimensions."""
import argparse
from collections import Counter
import json
from pathlib import Path

from inventory import sha
from run import read


def newest(folder):
    return read(sorted(folder.glob("summary-*.json"))[-1])


def ledger(folder):
    return Counter((frame["frame_id"],r["dimension_id"],json.dumps(r,sort_keys=True))
                   for frame in read(folder/"index/catalog.json")["frames"] for r in frame["nominations"])


def verify(root,repeated,ablations,checkpoint):
    a,b = [newest(d)["results"] for d in (root,repeated)]
    other = {r["source_sha256"]:r for r in b}
    assert len(a)==len(b)
    items={}
    for r in a:
        name=r["name"]
        second=other[r["source_sha256"]]
        assert r["state"]==second["state"]=="complete"
        assert all(r[k]==second[k] for k in ("pool","nominations","score"))
        assert ledger(root/name)==ledger(repeated/name)
        assert all(sha(root/name/path)==sig for path,sig in r["artifacts"].items())
        items[name]={"peak_indexer_bytes":second["peak_memory"],"verified_originals":r["originals"]}
    phases={}
    for i in range(1,7):
        dim=f"D{i}"
        fixture="camera" if i==4 and (ablations/"D4-camera").exists() else "reel"
        source=ledger(root/fixture)
        path=ablations/("D4-camera" if fixture=="camera" else dim)/fixture
        assert Counter({k:v for k,v in source.items() if k[1]!=dim})==ledger(path)
        phases[dim]={"clip":fixture,"removed_records":sum(v for k,v in source.items() if k[1]==dim)}
    done=read(checkpoint/"long_street/result.json")
    assert done["windows_reused"]>0
    assert ledger(checkpoint/"long_street")==ledger(root/"long_street")
    return {"repeated_cases":items,"dimension_isolation":phases,"durable_windows_reused":done["windows_reused"]}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for name in ("root","repeated","ablations","checkpoint"):
        cli.add_argument(f"--{name}",type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(verify(args.root,args.repeated,args.ablations,args.checkpoint),indent=2))
