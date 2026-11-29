"""Trace the established M4 residual through M7 and retain repeatably supported local patches."""

from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np

from dacf_research.prepare_inputs import digest
from if16_research import nominate as d
from if16_research.select import merge
from if17_research.catalog import build_catalog
from partial_modules_stage1.study import root
from partial_modules_stage6.downstream import blocks
from partial_modules_stage8.m4 import ScopedForeground, references, nominations


def raster_from_fits(worker, measured):
    w,h = worker.size
    stack, masks = [], []
    for ref in measured['fit_refs']:
        affine = np.float32(ref['matrix'])
        stack.append(cv2.warpAffine(worker.colors[ref['pts']], affine, (w,h), borderMode=cv2.BORDER_REPLICATE))
        masks.append(cv2.warpAffine(np.ones((h,w),np.float32),affine,(w,h)) > .999)
    pixels = np.asarray(stack)
    target = worker.colors[measured['pts']]
    valid = np.logical_and.reduce(masks)
    delta = np.max(np.abs(target-np.median(pixels,axis=0)),axis=-1)
    minimum = d.COMPONENTS['delta']
    direct = np.max(np.abs(target - pixels), axis=-1) >= minimum
    return (delta >= minimum) & valid, direct & valid


def components(mask):
    _, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask), connectivity=8)
    return ids, [{'label':i,'bbox':[int(x),int(y),int(w),int(h)],'pixels':int(area)}
                for i,(x,y,w,h,area) in enumerate(stats[1:],1)]


def nominate_patch(mask, direct, ids, raw):
    area_cap = d.COMPONENTS['max_component_area_fraction']
    if mask.mean() > area_cap:
        return []
    # Bridge proximity in the same measured patch only. Confirmation uses the original pixels,
    # never the filled closing mask, and at least two exact observed reference frames.
    grouped = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    groups, shapes = components(grouped)
    outcomes = []
    for row in shapes:
        x,y,w,h = row['bbox']
        if min(w,h)<2 or w*h>mask.size*area_cap:
            continue
        active = (groups==row['label']) & mask
        fragment_ids = [int(key) for key in np.unique(ids[active]) if key]
        if len(fragment_ids)<2 or active.sum()<d.COMPONENTS['min_component_pixels']:
            continue
        # Use the inherited compactness minimum on truly measured grouped pixels.
        if active.sum()/(w*h)<d.RULES['local']['minimum_compactness']:
            continue
        concordant = [i for i, raster in enumerate(direct) if (raster & active).sum() >= active.sum()/2]
        if len(concordant)>=2:
            outcomes.append(row | {'input_fragments':[raw[i-1] for i in fragment_ids],
                'raw_supported_pixels':int(active.sum()),'reference_slots':concordant})
    return outcomes


def inspect(worker, measured, option):
    if measured['state'] in ('quality_abstention','registration_abstention'):
        return {'fit_state':measured['state'],'mask_state':'not_evaluated','patches':[],'raw_components':[]}
    mask,direct = raster_from_fits(worker, measured)
    ids, raw = components(mask)
    fitting = []
    for component in raw:
        x,y,w,h = component['bbox']
        pad = d.RULES['local']['border_px']
        if component['pixels'] < d.COMPONENTS['min_component_pixels'] or min(w,h)<2:
            first = 'legacy_component_size_or_extent'
        elif x<pad or y<pad or x+w>mask.shape[1]-pad or y+h>mask.shape[0]-pad:
            first = 'legacy_border'
        elif component['pixels']/(w*h)<d.RULES['local']['minimum_compactness']:
            first = 'legacy_compactness'
        elif component['pixels']>mask.size*d.RULES['local']['max_region_fraction']:
            first = 'legacy_local_area'
        else:
            first = 'component_passed_shape'
        fitting.append(component | {'first_legacy_stage':first})
    proposed = nominate_patch(mask,direct,ids,raw) if option in ('past','future','wide') else []
    return {'fit_state':measured['state'],'mask_state':'above_component_threshold' if raw else 'none',
        'raw_above_threshold':int(mask.sum()),'raw_components':fitting,
        'patches':proposed,'median_RGBA_is_not_a_source':True}


def enhanced(worker, measured, option):
    legacy = [row | {'direction':option,'domain':measured['domain']['root'],
               'comparison_frame_ids':[ref['root'] for ref in measured['fit_refs']]}
              for row in nominations(worker, measured, option)]
    debug = inspect(worker, measured, option)
    reasons = []
    for r in debug['patches']:
        proof = measured['domain']['root']
        references = [measured['fit_refs'][i]['root'] for i in r['reference_slots']]
        evidence = root('m4-repeated-fragments-v9', proof,r['bbox'],r['input_fragments'],references)
        reasons.append({'dimension_id':'D1','role':'repeatable_registered_local_residual_patch',
            'pts':measured['pts'],'source_root':measured['original'],'applicable_region':r['bbox'],
            'calculation_id':evidence,'comparison_frame_ids':references,'domain':proof,'direction':option,
            'raw_component_count':len(r['input_fragments']),'patch_support_pixels':r['raw_supported_pixels'],
            'claim_scope':'local contrast in observed pixels; no object extent, physical identity or motion label'})
    # D3 remains an independently supported relation/edge reason and is never copied from D1.
    return legacy, reasons, debug


def run(rows, option):
    start = perf_counter()
    worker = ScopedForeground(rows)
    results, old, new, skipped = [], [], [], []
    for context, samples in blocks(rows, None):
        pts = [p['pts'] for p in samples]
        for i,p in enumerate(pts):
            pair = references(pts,i,option)
            if not pair:
                skipped.append(p)
            for refs in pair:
                direction = ('past' if refs[-1]<p else 'future') if option=='complement' else option
                state = worker.measure_domain(p,refs,direction)
                previous, extras, debug = enhanced(worker,state,direction)
                old.extend(previous)
                new.extend(extras)
                results.append({'context':context,'measurement':state,'debug':debug,
                                'legacy_nomination_ids':[x['calculation_id'] for x in previous],
                                'extra_nomination_ids':[x['calculation_id'] for x in extras]})
    return {'old':old,'extra':new,'states':results,'unscheduled_pts':skipped,'registration_attempts':worker.calls,
            'extra_decodes':0,'seconds':perf_counter()-start}


def catalog(folder, inputs, case_rows, first, supplement, spec):
    folder.mkdir()
    source = {'sha256':spec['sha256'],'path':spec['source'],'time_base':spec['time_base'],
              'probe':dict(zip(('width','height'),case_rows[0]['native_size']))}
    index = {r['pts']:i for i,r in enumerate(case_rows)}
    channels = defaultdict(list)
    held_outside_pool = []
    for item in first:
        if item['pts'] not in index:
            # Some frozen FIRST artifacts from historical windows used a different exact native clock subset.
            # Their original catalogue still exists and is included in scoring via the global frozen union.
            held_outside_pool.append(item)
            continue
        i=index[item['pts']]
        channels[item['dimension_id']].append(item | {'sample':i,'frame_id':case_rows[i]['id']})
    for item in supplement:
        i = index[item['pts']]
        parents = item.get('comparison_frame_ids', item.get('actual_comparison_roots', []))
        proposal = d.proposal(item['dimension_id'],item['role'],i,[item['calculation_id']],
                              'scoped_registered_residual',parents,region=item['applicable_region'],
                              direction=item.get('direction'), source_receipt=item.get('domain'))
        channels[item['dimension_id']].append(proposal | {'frame_id':case_rows[i]['id']})
    library = merge(case_rows,source,channels)
    native = {}
    retained_pts = {a['pts'] for a in library}
    for row in case_rows:
        if row['pts'] in retained_pts:
            path = inputs/row['png']
            native[row['id']] = {'path':str(path),'sha256':row['png_sha256'],'pts':row['pts'],
                                 'source_frame':row['source_frame'],'time_base':row['time_base'],
                                 'width':row['native_size'][0],'height':row['native_size'][1],'native_orientation':True}
            assert digest(path)==row['png_sha256']
    delivered = build_catalog(library,source,native,folder)
    rows = {x['pts']:x['nominations'] for x in delivered}
    by_root = {root for o in rows.values() for r in o for root in r['evidence_root_ids']}
    assert {r['calculation_id'] for r in supplement}<=by_root
    return {'catalogued_actual_pts':sorted(rows),'all_supplement_reasons_locatable':True,
            'frozen_history_items_outside_replayed_address_set':len(held_outside_pool)}
