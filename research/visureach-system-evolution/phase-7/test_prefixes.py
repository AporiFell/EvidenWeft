"""Independent finite truth table for the phase-4 research object. No product receipts emitted."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'phase-4'))
from evidence_state import Evidence, Scope


def oracle(chars):
    # Index in the ordered source frame set, never time interpolation.
    hit = chars.index('G') if 'G' in chars else None
    if hit is None:
        state = 'absent_on_frame_set' if set(chars) == {'R'} else 'unknown'
        return state, state, None
    return 'present', 'first' if all(c == 'R' for c in chars[:hit]) else 'unknown', hit


class PrefixTests(unittest.TestCase):
    def test_all_seven_slot_projections(self):
        clock = (8000, 8250, 8500, 8750, 9000, 9250, 9500)
        scope = Scope('0'*64, 'unit', 'marker', 1, '1/1000', clock, 8000, 9750, (24,32,36,36))
        for chars in product('RG?-', repeat=len(clock)):
            book = Evidence(scope)
            # Only test answer projection here. Real receipt ingestion is tested in VisuReach.
            book.visual = {t:({'R':'draft','G':'stored','?':'unreadable'}[c], str(t), None)
                           for t,c in zip(clock, chars) if c != '-'}
            exists, first, index = oracle(chars)
            self.assertEqual(book.answer('exists').status, exists, chars)
            actual = book.answer('first')
            self.assertEqual(actual.status, first, chars)
            self.assertEqual(actual.witness, None if index is None else clock[index], chars)
            self.assertEqual(book.unseen, tuple(t for t,c in zip(clock, chars) if c == '-'))
            self.assertEqual(book.unreadable, tuple(t for t,c in zip(clock, chars) if c == '?'))
            for kind in ('click','persistence'):
                self.assertEqual(book.answer(kind).status, 'unknown')


if __name__ == '__main__':
    unittest.main()
