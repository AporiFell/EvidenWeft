"""Score separate native-image, legacy rectangle, and measured-mask endpoints."""
import argparse
from collections import Counter
import gzip
import json
from math import ceil
from pathlib import Path

from stage11 import read, score, write


def ordered(proofs, roles):
    tick=float("-inf")
    for role in roles:
        tick=next((p for p in proofs.get(role,[]) if p>tick),None)
        if tick is None:
            return False
    return True


def crop_overlap(measurement, role_rect, native):
    w,h=measurement["grid_size"]
    left,top,w_box,h_box=role_rect
    x0,y0,x1,y1=left*w/native[0],top*h/native[1],(left+w_box)*w/native[0],(top+h_box)*h/native[1]
    dw,_=measurement["mask_size"]
    x,y=measurement["mask_offset_xy"]
    first,last=ceil(x0),ceil(x1)
    good=0
    for start,length in measurement["mask_runs_row_major"]:
        row,col=divmod(start,dw)
        while length:
            here=min(length,dw-col)
            if y0<=y+row<y1:
                good+=max(0,min(x+col+here,last)-max(x+col,first))
            length-=here
            row+=1
            col=0
    return good


def evaluate(arms, spec, witness, pool, native):
    coverage={}
    relations=spec.get("assessment",{}).get("relations",[])
    annotated={x["id"]:x for x in spec.get("assessment",{}).get("roles",[])}
    inventory={k:{r["pts"] for r in v} for k,v in arms.items()}
    totals={k:dict.fromkeys(["L2_exact","L2_semantic","IoU_assessable",
                            "L3_IoU_0_20","new_mask_evidence_roles","ordered_exact","ordered_semantic"],0) for k in arms}
    for arm, rows in arms.items():
        exact,semantic={},{}
        licensed={r["pts"]:r["nominations"] for r in rows}
        strict=score(spec,rows)
        for role,image in witness.items():
            witnesses=set(image["exact"])
            same=set(image.get("outside_same_state",[]))
            pts=witnesses|same
            target=annotated.get(role,{})
            local=[]
            if target.get("native_roi"):
                for p in sorted(witnesses&licensed.keys()):
                    if any(("mask_runs_row_major" in (m:=r.get("measurement",{})) and
                        crop_overlap(m,target["native_roi"],native)>=max(18,.2*m["pixels"]))
                        for r in licensed[p]):
                        local.append(p)
            exact[role]=sorted(witnesses&inventory[arm])
            semantic[role]=sorted(pts&inventory[arm])
            coverage.setdefault(role,{})[arm]={"L0_exact_reviewed":sorted(witnesses),
                "L1_exact_reviewed":sorted(witnesses&pool),"L2_exact":exact[role],"L2_semantic":semantic[role],
                "L3_old_box_IoU":strict["roi_support_pts"].get(role),"L3_changed_support_hits_rank_diagnostic":local,
                "L4":"separate Agent transcripts"}
            totals[arm]["L2_exact"]+=bool(exact[role])
            totals[arm]["L2_semantic"]+=bool(semantic[role])
            totals[arm]["new_mask_evidence_roles"]+=bool(local)
        totals[arm]["IoU_assessable"]=strict["roles_assessable"]
        totals[arm]["L3_IoU_0_20"]=strict["roles_covered"]
        evaluation_chains=[chain for chain in relations if all(k in witness for k in chain)]
        totals[arm]["ordered_exact"]=sum(ordered(exact,chain) for chain in evaluation_chains)
        totals[arm]["ordered_semantic"]=sum(ordered(semantic,chain) for chain in evaluation_chains)
    return {"witnesses":coverage,"counts":totals,
            "reviewed_role_count":len(witness),"reviewable_ordered_combos":sum(all(k in witness for k in c) for c in relations)}


def complement(arms):
    output={}
    for arm in ("A","B","C","E"):
        sets={"D2":{},"D3":{}}
        kinds=Counter()
        for row in arms[arm]:
            for reason in row["nominations"]:
                if reason["evidence_family"] not in {"stage11_registered_pair","stage12_independent_measurement"}:
                    continue
                kind=reason.get("measurement",{}).get("kind",reason["role"])
                sets[reason["dimension_id"]].setdefault(row["pts"],set()).update(reason["evidence_root_ids"])
                kinds[kind]+=1
        d2,d3=sets.values()
        output[arm]={"D2_only_pts":sorted(d2.keys()-d3.keys()),"D3_only_pts":sorted(d3.keys()-d2.keys()),
            "shared_pts":sorted(d2.keys()&d3.keys()),"kind_counts":dict(kinds),
            "D2_roots":{p:sorted(v) for p,v in d2.items()},"D3_roots":{p:sorted(v) for p,v in d3.items()}}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("arms","witnesses","sources","cases","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir()
    w=read(a.witnesses)
    specs={c["name"]:c for c in read(a.cases)["cases"]}
    summary={}
    for case, spec in specs.items():
        with gzip.open(a.arms/case/"arms.json.gz","rt",encoding="utf-8") as f:
            arms=json.load(f)
        pool=read(a.sources/case/"frame_receipts.json")
        result=evaluate(arms,spec,w.get(case,{}),{r["pts"] for r in pool},pool[0]["native_size"])
        summary[case]={k:v for k,v in result.items() if k!="witnesses"}
        summary[case]["candidate_cost_and_scope"]=read(a.arms/case/"result.json")
        write(a.out/(case+".json"),result)
        with gzip.open(a.out/(case+"-relation.json.gz"),"wt",encoding="utf-8") as f:
            json.dump(complement(arms),f,ensure_ascii=False)
    write(a.out/"summary.json",summary)
