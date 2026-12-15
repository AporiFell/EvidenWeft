"""Local votes, authority and late composition on synthetic support."""
from dataclasses import replace
import unittest

"""Hand-constructed judgments testing the contract, NOT model inference or video accuracy."""
from evidenweft_runtime.qcsf.scope import Point, Vote, Binding, HostScope, admit, select, encode, digest, counterfactual


def fixture():
    # Two similar marked objects. The first recurs across cuts; a single-tick transfer
    # at 6 coexists with longer visibility. A run can contain motion of different objects.
    runs = [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3]
    points = tuple(Point(i, i*100, group, i == 6, .1 if i == 6 else .3, None)
                   for i, group in enumerate(runs))
    b = Binding(digest("fixture"), 0, (1, 1000), (0, 1200), digest("transfer"),
                digest("injected"), digest(runs), digest([(p.ordinal, p.pts) for p in points]),
                "marked-object-at-transfer", 3)
    return admit(b, points, HostScope(b, b.span))


def run():
    panel = fixture()
    b = panel.binding
    # Independent raw queues from two hypothetical detectors. 5 and 6 are adjacent
    # with the same visual run but cannot be collapsed to a single event.
    appearance, transfer = {0, 1, 2, 6, 10, 11}, {4, 5, 6, 8}
    a = Vote(b, "appearance", (5, 1, 10), frozenset({5, 6}), "shape_uncertain",
             encode(dict(visible=sorted(appearance))))
    y = Vote(b, "motion", (8, 5, 4), frozenset({1}), "below_motion_threshold",
             encode(dict(changes=sorted(transfer))))
    p = panel.add(a).add(y)
    shared = sorted(appearance & transfer)
    # This is a new *positive* dimension, not a global AND filter on the pool.
    joint = Vote(b, "conjunction", tuple(shared), frozenset(), "no_exclusions",
                 encode(dict(parents=[a.role, y.role], cooccur=shared)))
    extension = p.add(joint)
    return dict(type="constructed_judgments_only", candidate_support=len(panel.support),
                simple=select(p, "union"), scoped=select(p, "local"),
                global_A=counterfactual(p, "appearance"), global_B=counterfactual(p, "motion"),
                a_raw=select(p, a.role), b_raw=select(p, y.role),
                address_5=p.inspect(5)["by_role"], address_6=extension.inspect(6)["by_role"],
                new_dimension=select(extension, "local"), still_available=extension.inspect(9)["by_role"],
                before_unchanged=select(p, "local"))


class Tests(unittest.TestCase):
    def test_self_veto_and_late_joint(self):
        r = run()
        self.assertEqual(r["a_raw"], [5, 1, 10])
        self.assertEqual(r["b_raw"], [8, 5, 4])
        self.assertEqual(r["simple"], [5, 8, 1])
        self.assertEqual(r["scoped"], [1, 8, 10])
        self.assertEqual(r["address_5"], {"appearance": "local_exclusion", "motion": "nominated"})
        self.assertIn(5, r["b_raw"])
        self.assertNotIn(5, r["global_A"])
        self.assertIn(6, r["new_dimension"])
        self.assertNotIn(6, r["a_raw"] + r["b_raw"])
        self.assertEqual(r["before_unchanged"], r["scoped"])
        self.assertEqual(set(r["still_available"].values()), {"no_nomination"})

    def test_address_survives_via_peer(self):
        p = fixture()
        v = Vote(p.binding, "appearance", (6, 1, 2), frozenset({6}), "low", b"raw")
        w = Vote(p.binding, "motion", (6, 9, 3), frozenset(), "none", b"raw")
        q = p.add(v).add(w)
        self.assertIn(6, select(q, "local"))
        self.assertNotIn(6, counterfactual(q, v.role))
        self.assertEqual(select(q, "local"), [1, 6, 2])
        self.assertTrue(q.inspect(6)["point"].low)

    def test_host_only_hard_gate(self):
        p = fixture()
        b = p.binding
        narrow = admit(b, p.support, HostScope(b, (100, 1100), ((3, 300, digest("verified")),)))
        self.assertEqual(set(dict(narrow.hard)), {0, 3, 11})
        v = Vote(b, "X", (3,), frozenset(), "source_invalid", b"raw")
        self.assertRaises(ValueError, narrow.add, v)
        self.assertRaises(ValueError, admit, b, p.support, v)
        self.assertRaises(ValueError, admit, b, p.support, HostScope(b, (0, 1300)))
        self.assertRaises(ValueError, admit, b, p.support, HostScope(b, b.span, ((3, 301, digest("x")),)))
        self.assertRaises(ValueError, admit, b, p.support, HostScope(b, b.span, ((3, 300, "low"),)))
        self.assertFalse(p.add(v).hard)

    def test_unknown_or_empty(self):
        p = fixture()
        self.assertEqual(p.inspect(99), {"state": "unknown"})
        self.assertEqual(select(p), [])
        self.assertEqual(p.inspect(1)["by_role"], {})
        self.assertRaises(ValueError, select, p, "unsafe_A")

    def test_invalid_vote(self):
        p = fixture()
        v = Vote(p.binding, "X", (1,), frozenset(), "none", b"raw")
        for order in [(1, 1), (15,), (True,), (0, 1, 2, 3), [1]]:
            self.assertRaises(ValueError, p.add, replace(v, order=order))
        self.assertRaises(ValueError, p.add(v).add, v)
        self.assertRaises(ValueError, p.add, replace(v, binding=replace(p.binding, stream=1)))
        self.assertRaises(ValueError, p.add, replace(v, binding=replace(p.binding, query="new")))
        self.assertRaises(ValueError, p.add, replace(v, binding=replace(p.binding, k=4)))
