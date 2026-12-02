"""Join real attachment receipts and prepare separately blinded judgement packets."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
        f.write('\n')


def digest(path):
    with path.open('rb') as file:
        return file_digest(file,'sha256').hexdigest()


def ledger(folder, source):
    records = {}
    for path in sorted((folder/'cache'/'active-journal-v3').glob('*.jsonl')):
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('video_sha256')==source:
                records[row.get('journal_id',line)] = row
    originals = {}
    derived = {}
    for entry in records.values():
        if entry.get('event') in {'source_resample','delivery_request'}:
            for frame in entry.get('frames',[]):
                if frame.get('attachment_sha256'):
                    originals[frame['evidence_id']] = frame|{'kind':'original','origin':entry['event']}
        if entry.get('event')=='derived_image' and entry.get('attachment_sha256'):
            derived[entry['derived_id']] = entry|{'kind':'crop','origin':'evidence_crop'}
    return list(records.values()), originals, derived


def public_text(e):
    content=e.get('data',{}).get('message',{}).get('content',[])
    return '\n'.join(t.get('text','') for t in content if t.get('type')=='text')


def roles(pts, rubric):
    return [name for name,r in rubric.get('roles',{}).items() if any(a<=pts<=b for a,b in r['windows'])]


def decode_tool(text):
    try:
        result=json.loads(text)
    except (ValueError,TypeError):
        return {}
    return result if isinstance(result,dict) else {}


def audit(folder, rubric):
    result=read(folder/'result.json')
    events=read(folder/'events.json')
    plan=read(folder/'plan.json')
    source=result['source_sha256']
    timing=result['events_elapsed_seconds']
    assert len(events)==len(timing)
    rows,originals,derived=ledger(folder,source)
    indexed=defaultdict(list)
    for name,row in (originals|derived).items():
        indexed['sha256:'+row['attachment_sha256']].append((name,row))
    tool_results={r['event_index']:r for r in result['tool_results']}
    attachments=[]
    for a in result['images']:
        ref=a['attachment']
        matches=indexed[ref['attachmentId']]
        event_index=a['event_index']
        # Crop receipts expose a derived ID in JSON. Identical crops may share a
        # payload hash, but each delivery still has its own parent association.
        details=decode_tool(tool_results.get(event_index,{}).get('text'))
        expected=a.get('evidence_id') or details.get('derived_id')
        paired=next(((k,z) for k,z in matches if k==expected),None)
        if paired is None and len(matches)==1:
            paired=matches[0]
        item={'at_seconds':timing[event_index],'event':event_index,'attachment_id':ref['attachmentId'],
              'size':[ref['width'],ref['height']],'bytes':ref.get('bytes',0),
              'later_assistant_message':a['followed_by_model_reply'],'kind':'unmatched'}
        if paired:
            k,row=paired
            orig=originals.get(k) if row['kind']=='original' else originals.get(row['parent_evidence_id'])
            item.update(kind=row['kind'],reference=k,parent=row.get('parent_evidence_id'),origin=row['origin'],
                        exact_pts=orig['pts'] if orig else None,native_xywh=row.get('native_xywh'),
                        source_frame=orig.get('source_frame') if orig else None,
                        in_catalogue=orig.get('in_catalog') if orig else None,
                        source_sha256=source,time_base=plan['time_base'],witness_candidates=roles(orig['pts'],rubric) if orig else [])
        attachments.append(item)
    calls={row['callId']:row for row in result['calls'] if row.get('callId')}
    chronology=[]
    for record in result['tool_results']:
        at=record['event_index']
        message=events[at].get('data',{}).get('message',{})
        call_id=record['call'] or message.get('toolCallId')
        call=calls.get(call_id,{})
        arguments=call.get('arguments')
        if isinstance(arguments,str):
            arguments=decode_tool(arguments)
        chronology.append({'at_seconds':timing[at],'event':at,'tool':call.get('name'),'arguments':arguments,
                           'call_id':call_id,
                           'output':record['text'],'actual_attachments':record['images'],'error':record['error']})
    use_routes=[]
    for row in chronology:
        data=decode_tool(row['output'])
        channel=(row['arguments'] or {}).get('channel')
        if row['tool']=='evidence_routes' and channel=='relation_evolution':
            pts={p for item in (data.get('items') or []) if isinstance(item,dict)
                 for p in (item['pts'] if isinstance(item.get('pts'),list) else [])}
            actual=sorted({a['exact_pts'] for a in attachments if a['event']>row['event']
                           and a.get('exact_pts') in pts and a['kind']=='original'})
            use_routes.append({'event':row['event'],'returned_pts':sorted(pts),'subsequently_delivered_pts':actual,
                               'ordering_only_not_causal_proof':True})
    all_originals=[a for a in attachments if a['kind']=='original']
    witnessed={}
    for i,a in enumerate(attachments,1):
        if a['kind']=='original':
            for x in a.get('witness_candidates',[]):
                witnessed.setdefault(x,{'first_receipt':i,'elapsed_seconds':a['at_seconds'],'pts':a['exact_pts'],
                                       'later_model_message':a['later_assistant_message']})
    assistant=[{'at_seconds':timing[i],'event':i,'text':public_text(e)} for i,e in enumerate(events)
               if e.get('type')=='assistant/message' and public_text(e).strip()]
    refs={a['reference']:a for a in attachments if a.get('reference')}
    claims=[]
    for f in (result.get('answer') or {}).get('facts',[]):
        if isinstance(f,dict):
            claims.append(f|{'resolved_references':[refs.get(r,{'reference':r,'kind':'unverified'})
                                                    for r in f.get('evidence_ids',[])]})
    return {k:result[k] for k in ('id','case','arm','state','source_sha256','route_verified','usage','wall_seconds','kind','stop')} | {
        'calls':dict(Counter(x['name'] for x in result['calls'])),'tool_results':chronology,'originals':len(all_originals),
        'crops':sum(a['kind']=='crop' for a in attachments),'unknown_attachments':sum(a['kind']=='unmatched' for a in attachments),
        'distinct_original_pts':sorted({a['exact_pts'] for a in all_originals}),
        'distinct_off_catalogue_original_pts':sorted({a['exact_pts'] for a in all_originals if a['in_catalogue'] is False}),
        'original_delivery_repeats':len(all_originals)-len({a['exact_pts'] for a in all_originals}),
        'attachments':attachments,'public_assistant_text':assistant,'claims':claims,
        'unresolved_final':(result.get('answer') or {}).get('unknown',[]),
        'first_source_witness_receipts':witnessed,'evolution_route_queries':use_routes,
        'goal_records':[r for r in rows if r.get('event')=='goal'],
        'observation_revisions':[r for r in rows if r.get('event')=='observation_revision']}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--rubric',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    lock=read(a.native/'lock.json')
    assert digest(a.rubric)==lock['rubric_sha256']
    truth=read(a.rubric)
    a.out.mkdir()
    selection=[]
    for file in sorted(a.native.glob('*/result.json')):
        info=read(file)
        rec=audit(file.parent,truth[info['case']] if info['kind']=='observation' else {})
        selection.append(rec)
    write(a.out/'consumption-private.json',selection)
    blind={}
    mapping={}
    for rec in selection:
        if rec['kind']!='observation' or rec['state']!='completed':
            continue
        label='R'+sha256((rec['source_sha256']+rec['id']+'stage19-blind').encode()).hexdigest()[:8]
        mapping[label]={k:rec[k] for k in ('id','case','arm')}
        blind[label]={k:rec[k] for k in ('case','public_assistant_text','claims','unresolved_final','attachments')}
    write(a.out/'blind-review-input.json',{k:blind[k] for k in sorted(blind)})
    write(a.out/'blind-arm-map-private.json',mapping)
    print(len(selection),'session receipts and',len(blind),'completed observation replies eligible for blind review')


if __name__=='__main__':
    main()
