"""No model, media, or network dependency."""
import copy
import json
import unittest

import numpy as np

from evidenweft_runtime.qcsf.events import nominate


class Vectors(dict):
    request_sha256 = 'request'
    scorer_sha256 = 'scorer'


def state(angles, pts=None):
    field = dict(request_sha256='request', scorer_sha256='scorer', distributions={'q': {}},
                 unknown_display_runs=[[1, 2]], samples=[])
    vectors = Vectors()
    for i, angle in enumerate(angles):
        field['samples'].append(dict(ordinal=2*i, pts=pts[i] if pts else i*10,
                                     matches={'q': dict(cosine=.15-i*.01, low=True)}))
        vectors[2*i] = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    return field, vectors


class EventTests(unittest.TestCase):
    def test_equal_adjacent_scores_are_not_an_event(self):
        f, v = state([0, 0, 1, 0])
        for s in f['samples']:
            s['matches']['q']['cosine'] = .1
        before = copy.deepcopy(f)
        proposals = nominate(f, v, k=3, mode='event')['q']
        self.assertEqual([r['ordinal'] for r in proposals], [0, 4, 6])
        self.assertEqual([r['event_span'] for r in proposals], [[0, 10], [20, 20], [30, 30]])
        self.assertTrue(all(r['low'] and r['proposal_only'] and r['between_pts'] == 'unknown'
                            for r in proposals))
        self.assertEqual(before, f)
        json.dumps(proposals, allow_nan=False)

    def test_anchor_stops_transitive_chain(self):
        f, v = state([0, .3, .6])
        self.assertEqual(nominate(f, v, 2, 'adjacent')['q'][1]['ordinal'], 2)
        self.assertEqual(nominate(f, v, 2, 'event')['q'][1]['ordinal'], 4)

    def test_verified_relation_hint_can_only_split(self):
        f, v = state([0, 0, 0, 0])
        h = dict(request_sha256='request', scorer_sha256='scorer', pairs=[[2, 4]])
        self.assertEqual(nominate(f, v, 2, 'event', breaks=h)['q'][1]['ordinal'], 4)
        for kwargs in [dict(request_sha256='stale'), dict(scorer_sha256='old'), dict(pairs=[[0, 6]])]:
            with self.assertRaises(ValueError):
                nominate(f, v, breaks=h | kwargs)

    def test_support_and_revision(self):
        for mutate in [lambda v: setattr(v, 'request_sha256', 'other'),
                       lambda v: setattr(v, 'scorer_sha256', 'other'), lambda v: v.pop(0),
                       lambda v: v[0].fill(np.nan), lambda v: v[0].fill(0)]:
            f, v = state([0, 0])
            mutate(v)
            with self.assertRaises(ValueError):
                nominate(f, v)
        f, v = state([0, 0, 0, 0], [1, 2, 3, 999])
        self.assertEqual(nominate(f, v, 2, 'event')['q'][1]['ordinal'], 6)
        f['samples'][0]['pts'] = 2
        with self.assertRaises(ValueError):
            nominate(f, v)

    def test_cap_ties_and_empty(self):
        self.assertEqual(nominate({}, None), {})
        for n in [1, 3, 6]:
            f, v = state([.1]*n)
            for k in (1, 2, 6):
                for mode in ('event', 'fusion', 'topk', 'adjacent', 'time'):
                    picks = nominate(f, v, k, mode)['q']
                    self.assertEqual(len({x['ordinal'] for x in picks}), min(n, k))
                    self.assertEqual(len(picks), min(n, k))
        for k in (0, -1, True, 257, 3.5):
            with self.assertRaises(ValueError):
                nominate(f, v, k)
