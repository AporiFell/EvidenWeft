"""M2–M6 development path for scoped membership, core qualification and A/B comparison."""

from collections import Counter
from itertools import pairwise
from time import perf_counter

import cv2
import numpy as np

from dacf_research.field import correspond, fit
from partial_modules_stage1.study import root

LUMA_BIN = 7
MIN_COMMON_FRACTION = .50
MIN_REFERENCE_COUNT = 2


def box_mask(shape, box):
    x, y, width, height = box
    result = np.zeros(shape, dtype=bool)
    result[y:y+height, x:x+width] = True
    return result


def point_mask(points, box):
    x, y, width, height = box
    return np.all((points >= [x, y]) & (points < [x+width, y+height]), axis=1)


def cells(shape):
    h, w = shape
    return {f'{i},{j}': [i*w//3, j*h//2, (i+1)*w//3-i*w//3, (j+1)*h//2-j*h//2]
            for j in range(2) for i in range(3)}


class Comparison:
    def __init__(self, rows):
        self.bank = rows
        self.matches = {}
        self.measures = {}

    def points(self, source, target):
        key = tuple(sorted((source, target)))
        if key not in self.matches:
            a, b = (self.bank[p] for p in key)
            matches = correspond(a['descriptor'][1], b['descriptor'][1])
            self.matches[key] = tuple(row['xy'][np.array([m[axis] for m in matches], dtype=int)]
                                      for axis, row in enumerate((a, b)))
        points = self.matches[key]
        return points if key[0] == source else points[::-1]

    def pair(self, ref, query, box):
        key = (ref, query, tuple(box))
        if key not in self.measures:
            self.measures[key] = self.measure(ref, query, box)
        return self.measures[key]

    def measure(self, ref, query, box):
        a, b = self.bank[ref], self.bank[query]
        x, y = self.points(ref, query)
        xa, yb = point_mask(x, box), point_mask(y, box)
        local, _ = fit(x, y, xa & yb)
        ctx, affine = fit(x, y, ~xa & ~yb)
        calculation = root('ab-cell-v9', a['id'], b['id'], box)
        result = {'root': calculation, 'source_roots': [a['id'], b['id']], 'pts': [a['pts'], b['pts']],
            'analysis_xywh': box, 'local': local, 'outside_context': ctx}
        if affine is None:
            return result | {'state': 'correspondence_insufficient', 'pixel_count': 0}
        h, w = b['gray'].shape
        inside = box_mask((h,w), box)
        aligned = cv2.warpAffine(a['gray'].astype(np.float32), affine, (w,h))
        visible = cv2.warpAffine(np.ones(a['gray'].shape, np.float32), affine, (w,h)) > .999
        # Restrict pixel claims to observed geometry support. Exclude the investigated tile from the
        # fit, and use projection-checked support points to identify the interpolated image domain.
        evidence = np.array(ctx['fit_points'] + ctx['held_points'], np.float32)
        errs = np.linalg.norm(evidence[:, :2] @ affine[:, :2].T + affine[:, 2] - evidence[:, 2:], axis=1)
        hull = np.zeros((h,w), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.int32(np.rint(evidence[errs <= ctx['p90_px'] + 1e-5, 2:]))), 1)
        domain = visible & (hull > 0)
        local_pixels, context_pixels = inside & domain, ~inside & domain
        overlap = float(local_pixels.sum() / inside.sum())
        camera_coverage = float((inside & visible).sum() / inside.sum())
        scoped = result | {'visible_warp_fraction': camera_coverage, 'held_geometry_roi_fraction': overlap,
                           'pixel_count': int(local_pixels.sum()), 'context_pixels': int(context_pixels.sum())}
        if camera_coverage < MIN_COMMON_FRACTION:
            return scoped | {'state':'outside_reference_visible_domain'}
        if overlap < MIN_COMMON_FRACTION or not context_pixels.any():
            return scoped | {'state':'unassessable_extrapolation'}
        delta = b['gray'].astype(np.float32) - aligned
        offset = float(np.median(delta[context_pixels]))
        residual = np.abs(delta - offset)
        target, rest = float(residual[local_pixels].mean()), float(residual[context_pixels].mean())
        state = 'comparable_consistent' if target <= LUMA_BIN else (
            'comparable_local_difference' if target > rest else 'comparable_competing_difference')
        return scoped | {'state': state, 'target_MAD_8bit':target, 'context_MAD_8bit':rest, 'offset_8bit':offset,
            'units': 'arithmetic mean absolute luma difference over valid projected pixel centers'}

    def observation(self, query, a, b):
        row = self.bank[query]
        profiles = []
        for cell, box in cells(row['gray'].shape).items():
            ref_groups = {'a': [self.pair(p, query, box) for p in a if p != query],
                          'b': [self.pair(p, query, box) for p in b if p != query]}
            side = {}
            for label, comparisons in ref_groups.items():
                support = [x['root'] for x in comparisons if x['state']=='comparable_consistent']
                contrasted = [x['root'] for x in comparisons if x['state']=='comparable_local_difference']
                local = [x['root'] for x in comparisons if x['local']['state']=='heldout_supported']
                side[label] = {'supports_member':len(support)>=MIN_REFERENCE_COUNT, 'positive_roots':support,
                    'positive_local_geometric_roots':local, 'localized_difference_roots':contrasted,
                    'availability':{x['root']:x['state'] for x in comparisons}}
            has_a, has_b = (side[k]['supports_member'] for k in ('a','b'))
            shared = has_a and has_b
            core = {k: side[k]['supports_member'] and not shared and
                    len(side[other]['localized_difference_roots']) >= MIN_REFERENCE_COUNT
                    for k,other in (('a','b'),('b','a'))}
            local_unknown = (not has_a and not has_b and all(
                len(side[k]['localized_difference_roots']) >= MIN_REFERENCE_COUNT for k in ('a','b')))
            profiles.append({'cell':cell,'analysis_xywh':box,'side':side,'shared':shared,
                'qualified_comparison_core':core, 'difference_against_both':local_unknown,
                'no_physical_identity_asserted':True})
        counts = Counter(k for cell in profiles for k,ve in cell['qualified_comparison_core'].items() if ve)
        member = {k:any(x['side'][k]['supports_member'] for x in profiles) for k in ('a','b')}
        return {'source_root':row['id'],'pts':row['pts'],'seconds':row['seconds'],'membership_support':member,
            'core_counts':dict(counts),'contains_independent_two_side_support':bool(counts['a'] and counts['b']),
            'shared_cells':[x['cell'] for x in profiles if x['shared']], 'cells':profiles}


def markers(rows, max_gap):
    comparisons = []
    xd = []
    for row in rows:
        b_core = sorted(x['cell'] for x in row['cells'] if x['qualified_comparison_core']['b'])
        unknown = [x['cell'] for x in row['cells'] if x['difference_against_both']]
        a_support = [x['cell'] for x in row['cells'] if x['side']['a']['supports_member']]
        comparisons.append({'pts':row['pts'],'seconds':row['seconds'],'source_root':row['source_root'],
                           'B_specific_cells':b_core,'A_supported_cells':a_support,'XD_candidate_cells':unknown if a_support else []})
    xb = []
    for i, (a,b) in enumerate(pairwise(comparisons)):
        if b['seconds']-a['seconds']>max_gap or a['source_root']==b['source_root']:
            continue
        common = set(a['B_specific_cells']) & set(b['B_specific_cells'])
        if common and not xb:
            xb.append({'previous_observed_pts':comparisons[i-1]['pts'] if i else None,
                       'first_confirmed_pts':a['pts'],'persistence_confirmation_pts':b['pts'],
                       'distinct_original_roots':[a['source_root'],b['source_root']],'cells':sorted(common),
                       'earlier_presence':'unknown','scope':'original sampled B-specific support; no physical crossing'})
        common = set(a['XD_candidate_cells']) & set(b['XD_candidate_cells'])
        if common:
            xd.append({'pts':[a['pts'],b['pts']],'independent_sample_roots':[a['source_root'],b['source_root']],
                       'cells':sorted(common),'scope':'unexplained against both measured comparisons while A has local support elsewhere'})
    return {'XB':xb[0] if xb else {'state':'insufficient_independently_confirmed_B_samples'},'XD':xd,
            'all_sampled_candidates': comparisons, 'Y': None}


def investigate(service, prototypes, requests, maximum_gap):
    start = perf_counter()
    a,b = prototypes
    before = len(service.measures), len(service.matches)
    calibration = set(a+b)
    ordered = sorted(set(requests),key=lambda p:service.bank[p]['pts'])
    rows = [service.observation(p,a,b) for p in ordered]
    held = [r for p,r in zip(ordered,rows) if p not in calibration]
    return {'prototype_pts':[[service.bank[p]['pts'] for p in side] for side in (a,b)],
        'calibration_source_roots':[service.bank[p]['id'] for p in sorted(calibration)],
        'samples':rows, 'held_samples':[r['pts'] for r in held], 'markers':markers(held,maximum_gap),
        'new_cell_measures':len(service.measures)-before[0], 'new_direct_descriptor_pairs':len(service.matches)-before[1],
        'seconds':perf_counter()-start}
