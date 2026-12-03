"""Join immutable retrieval output with protected observation slots and native pixels."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

from PIL import Image

from replay import HERE, read, dump, score

CR04 = HERE.parent / 'cloud-cr04'
sys.path.append(str(CR04))
from score import CompositeTruth, inspect_relations

BUDGETS = (4, 8, 12)
WITNESSES = {
    'cr04-d-repeated', 'cr04-d-micro', 'cr04-d-boundary', 'cr04-d-flash',
    'cr04-d-simple-static', 'cr04-h-screen', 'cr05-h-handover-a',
    'cr05-h-handover-b', 'cr05-h-crossed-pulses', 'cr05-h-emergence',
}


def digest(raw):
    return sha256(raw).hexdigest()


def attachment_digest(native_png):
    data = native_png.read_bytes()
    assert data.startswith(b'\x89PNG\r\n\x1a\n')
    # VisuReach's attachPng passes structural and image chunks to the attachment store.
    offset, payload = 8, [data[:8]]
    while offset < len(data):
        end = offset + 12 + int.from_bytes(data[offset:offset + 4], 'big')
        assert end <= len(data)
        if data[offset + 4:offset + 8] in (b'IHDR',b'PLTE',b'tRNS',b'IDAT',b'IEND'):
            payload.append(data[offset:end])
        offset = end
    return 'sha256:' + digest(b''.join(payload))


def address_sets(points, rubric, pixels):
    row = score(points, rubric)
    row['pixel_repeat'] = row['n'] - len({pixels[p] for p in points})
    return row


def reasons(catalog):
    by_root = defaultdict(set)
    cross_root_addresses = 0
    for frame in catalog['frames']:
        rows = frame['nominations']
        for n in rows:
            geometry = (str(n.get('applicable_region')), str(n.get('context_edge_xy')),
                        str(n.get('image_shift_xy')), n['dimension_id'], n['role'])
            for root in n['evidence_root_ids']:
                by_root[root].add(geometry)
        if any(a['dimension_id'] != b['dimension_id'] and
               not (set(a['evidence_root_ids']) & set(b['evidence_root_ids'])) for a,b in combinations(rows,2)):
            cross_root_addresses += 1
    return {'catalogue_addresses': len(catalog['frames']), 'listed_reason_rows': sum(len(f['nominations'])
                                                                                  for f in catalog['frames']),
            'distinct_root_ids': len(by_root), 'root_ids_multiple_reason_or_domain': sum(len(v)>1 for v in by_root.values()),
            'same_address_disjoint_cross_dimension_roots': cross_root_addresses}


def scope_score(doc, rubric, pts):
    result = {}
    for key, scope in doc['scopes'].items():
        if scope is None:
            continue
        lo,hi = scope['bounds_pts']
        in_range = [p for p in pts if lo<=p<=hi]
        roles = score(in_range, rubric)
        event = set(rubric['event_roles'])
        overlaps = 0
        if scope['native_xywh'] is not None and rubric['spec']['scene'] in {
            'micro','flash','crossed-pulses','limit-then-shift'
        }:
            x,y,w,h = scope['native_xywh']
            for frame in rubric['frames']:
                if frame['pts'] in in_range and frame['tiny_offset']>0:
                    affine = frame['affines'][-1]
                    px,py = affine[0][2]+5,affine[1][2]+4
                    overlaps += x<=px<x+w and y<=py<y+h
        entry = {'bounds_pts':scope['bounds_pts'],'range_seconds':scope['range_seconds'],'roi':scope['native_xywh'],
                 'event_roles':sorted(event.intersection(roles['roles'])),'known_pt_count':len(in_range),
                 'target_tile_affine_hits':overlaps,'original_comparison_pts':scope['original_pts'],
                 'roots':scope['roots']}
        result[key]=entry
    if doc['amr']:
        q=doc['amr']
        t,s=q['time'],q['space']
        result['amr']={'points':t['pts'],'direct':score([t['pts'][0],t['pts'][-1]],rubric),
                       'refined_originals':score(t['pts'],rubric),
                       'time_status':t['host_status'],'space_status':s['host_status'],
                       'time_calculations':len(t['scoped_calculations']),'space_calculations':len(s['scoped_calculations']),
                       'metadata_attachments':q['metadata_attachments']}
    return result


def witnesses(path, case, trial, truth, rubric, pixels):
    if case not in WITNESSES:
        return []
    choices = {trial['follow']['anchor']: 'explicit_anchor'}
    baseline = score(trial['matched']['A']['images'],rubric)['roles']
    for role in rubric['roles']:
        for mode in ('B','C','D'):
            selected = set(trial['matched'][mode]['images']).intersection(rubric['roles'][role])
            if role not in baseline and selected:
                choices[min(selected)] = 'matched_' + mode
                break
    for label in ('combined','time'):
        for p in trial['follow']['filled'][label][:1]:
            choices.setdefault(p,'follow_'+label)
    # A paired middle image or a physically inaccessible visibility slot remains an independent pixel witness.
    for role, times in rubric['roles'].items():
        if role in ('hidden','brief','transient','first-excursion','straddling-30s'):
            choices.setdefault(times[len(times)//2],'rubric_'+role)
    rows=[]
    for p,label in list(choices.items())[:5]:
        output = path/'witnesses'/case/f'{p}.png'
        output.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(truth.rgb(p)).save(output, optimize=True)
        match = [k for k,v in rubric['roles'].items() if p in v]
        rows.append({'case':case,'pts':p,'time_base':rubric['stream']['time_base'],'source_sha256':rubric['sha256'],
                     'native_rgb_sha256':pixels[p],'png_sha256':digest(output.read_bytes()),
                     'file':str(output.relative_to(path)),'selection':label,'roles':match})
    return rows


def score_case(root, query, case, output, old):
    folder = query/case
    raw = read(folder/'result.json.gz')
    scope = read(folder/'scopes.json.gz')
    rubric = read(root/'rubric'/f'{case}.json')
    bundle = root/'bundle'/case
    source = root/'media'/case/'source.mp4'
    assert raw['source_sha256']==scope['source_sha256']==rubric['sha256']
    truth = CompositeTruth(source,rubric)
    pixels={p:digest(truth.rgb(p).tobytes()) for p in truth.pts}
    assert all(pixels[int(p)]==h for p,h in rubric['review_rgb_sha256'].items())
    cat = read(bundle/'catalog.json')
    expected=[f['pts'] for f in cat['frames']]
    assert raw['candidateInventory']==expected
    assert raw['sourceInventory']==len(pixels)
    for m in raw['matched'].values():
        assert len(set(m['images']))==6 and set(m['images'])=={int(p) for p in m['native']}
        assert set(m['images'])<=set(expected)
        assert len([r for r in m['calls'] if r['tool'] not in ('video_open','observation_goal','delivery_request')])==4
    assert len({next(iter(row['accessCheck'].values())) for row in raw['matched'].values()})==1
    assert all(len(r['value']['images'])==r['attachments'] and
               all((im['width'],im['height'],im['mediaType'])==(320,180,'image/png') for im in r['value']['images'])
               for m in raw['matched'].values() for r in m['calls'] if r['tool']=='delivery_request')
    native_dir=folder/'source-native'/rubric['sha256']
    verified = {}
    receipt_sets = [raw['native']] + ([scope['amr']['originals']] if scope.get('amr') else [])
    for m in raw['matched'].values():
        receipt_sets.extend([m['native'],m['accessCheck']])
    for receipt_set in receipt_sets:
        for key,receipt in receipt_set.items():
            p = int(key)
            if p not in verified:
                img = native_dir/f'frame_{truth.pts[p]}.png'
                with Image.open(img) as decoded:
                    assert digest(decoded.tobytes()) == pixels[p]
                verified[p] = attachment_digest(img)
            assert verified[p] == receipt
    historical = CR04/'results'/'matrix'/f'{case}-chain-review.json.gz'
    if old:
        audited = read(historical)
    else:
        _,audited,_=inspect_relations(bundle,truth,rubric)
    assert set(audited)=={r['sequence_id'] for r in raw['evolutionFeatures']}
    evalpts = lambda pts: address_sets(pts,rubric,pixels)
    matched = {name:evalpts(row['images']) | {'raw_preferred':len(row['preferred']),
                        'outside_catalogue_access_verified':row['access_check_outside_catalogue']}
               for name,row in raw['matched'].items()}
    organization = {name:{str(k):evalpts(pts[:k]) for k in BUDGETS if len(pts)>=k}
                    for name,pts in raw['organizations'].items()}
    evolution={}
    for key,row in raw['evolution'].items():
        grades=[audited[x] for x in row['ids']]
        evolution[key]={'strict_states':dict(Counter(x['verification'] for x in grades)),
                        'candidate_only':evalpts(row['preferred']),'matched':evalpts(row['images']),
                        'windows_available':row['all_unique'],'rows':row['ids'],
                        'outside_catalogue_addresses':sum(p not in expected for p in row['preferred'])}
    anchor=raw['follow']['anchor']
    evidence={}
    for name,pts in raw['follow']['filled'].items():
        joint=evalpts([anchor,*pts])
        raw_pts=raw['follow']['raw'][name][:4]
        hit=evalpts([anchor,*raw_pts])
        anchor_roles=set(evalpts([anchor])['roles'])
        evidence[name]={'matched':joint,'pure':hit,'pure_address_count':len(raw_pts),
                        'new_roles':sorted(set(joint['roles'])-anchor_roles),
                        'pure_new_roles':sorted(set(hit['roles'])-anchor_roles)}
    ordered = scope_score(scope,rubric,pixels)
    return {'case':case,'cohort':'exposed' if old else 'holdout','sha256':rubric['sha256'],
            'rubric_sha256':digest((root/'rubric'/f'{case}.json').read_bytes()),
            'roles':rubric['roles'],'combinations':rubric['combinations'],
            'source_clock':list(pixels),'candidate_available':evalpts(expected),
            'matched':matched,'organization':organization,'evolution':evolution,
            'follow':evidence,'scopes':ordered,'anchor':anchor,
            'evolution_rows':len(audited),'audited_evolution_status':dict(Counter(x['verification'] for x in audited.values())),
            'verified_delivered_native_count':len(verified),'pool_pixel_repeat':len(pixels)-len(set(pixels.values())),
            'catalogue_pixel_repeat':len(expected)-len({pixels[p] for p in expected}),
            'reasons':reasons(cat),'native_delivery_repeat':sum(x.get('attachments',0) for x in raw['calls'])-len(raw['native']),
            'witnesses':witnesses(output,case,raw,truth,rubric,pixels)}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('query',type=Path)
    parser.add_argument('split',choices=('development','holdout'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--exposed',action='store_true')
    parser.add_argument('--only')
    args=parser.parse_args()
    for case in read(args.root/f'{args.split}.json'):
        if args.only and case!=args.only:
            continue
        row=score_case(args.root,args.query,case,args.output,args.exposed)
        dump(args.output/'scores'/f'{case}.json.gz',row)
        print(case,'scored',flush=True)
