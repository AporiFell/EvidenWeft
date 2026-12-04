"""Read-only progressive projection of the frozen CR-06 requirement form."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

from common import CR06, digest, dump, read
from form_cli import parse_form
from requirement import NAMES, PROFILES, TASKS, bytesize, context_payload, direct_filter, update


class RequirementView:
    def __init__(self, prediloom, plugin, header, matrix):
        sys.path.insert(0, str(prediloom.resolve()))
        import prediloom as pl

        self.pl = pl
        self.matrix_receipt = matrix
        self.profiles = {k: set(v[2].split()) for k, v in PROFILES.items()}
        self.matrix = pl.Matrix(NAMES, [[int(d in flags) for d in NAMES] for flags in self.profiles.values()],
                                ids=tuple(self.profiles))
        self.tools = read(plugin / 'video_observer_offline060/capability_catalog.json')['tools']
        assert all(v[0] in self.tools or v[0] == 'cr06:reference.py' for v in PROFILES.values())
        self.context = {'sha256': header['sha256'], 'time_base': header['time_base'], 'matrix': matrix}
        self.locators = {k: header[k] for k in ('matrix', 'measurements_and_delivery')}

    def handle(self, action):
        return self.context['sha256'] + '/' + action

    def requests(self, questions, excluded, goals, priorities):
        options = update(self.matrix, questions, excluded, self.pl)
        assert options == direct_filter(self.profiles, questions, excluded)
        full = context_payload(self.context, self.profiles, options, goals, priorities)
        compatible = []
        for row in full['options']:
            action = row['action']
            compact_weights = {}
            for key, w in row['current_scope']['weights'].items():
                compact_weights[key] = {'pass': w['pass'], 'fail': w['n'] - w['pass'] - w['unknown'],
                                        'unknown': w['unknown'], 'n': w['n'], 'weight': w['weight']}
            compatible.append({'id': action, 'support': row['theory'],
                               'methods': row['optional_methods'], 'weights': compact_weights,
                               'details': self.handle(action)})
        lightweight = {'source': self.context['sha256'], 'time_base': self.context['time_base'],
                       'compatible': compatible, 'priorities': dict(priorities)}
        return options, full, lightweight

    def expand(self, handle, options, goals, priorities, audit=False):
        source, sep, action = handle.partition('/')
        if not sep or source != self.context['sha256'] or action not in options:
            raise ValueError('Expected a handle for a compatible action on the same source')
        item = context_payload(self.context, self.profiles, [action], goals, priorities)['options'][0]
        if audit:
            definition = self.tools.get(item['tool'], {})
            scope = item['current_scope']['measurement_ref']
            ledger = self.matrix_receipt['B_native'].get(scope, {})
            return {'option': item, 'tool_reference': {
                        k: definition[k] for k in ('summary','preconditions','limitations') if k in definition},
                    'locators': self.locators, 'audit': {d: {
                        'calculation_roots': ledger[d].get('context_roots', []), 'method': 'B_native',
                        'original_pool': scope, 'pass_pts': ledger[d]['passed_pts'],
                        'fail_pts': ledger[d]['failed_pts'], 'unknown_pts': ledger[d]['unknown_pts']}
                        for d in goals if d in ledger}}
        return item


def protocol(prediloom, plugin, output):
    result_root = CR06 / 'results'
    catalogue = read(result_root / 'sources.json')
    cases = ('cr04-d-micro', 'cr04-d-screen', 'cr06-h-flat-interruption')
    records = []
    for i, (name, goals, questions, exclusions, priority) in enumerate(TASKS):
        case = cases[i % len(cases)]
        binding = catalogue[case]
        view = RequirementView(prediloom, plugin, binding, read(result_root / binding['matrix']))
        options, full, compact = view.requests(questions, exclusions, goals, priority)
        resolved = [view.expand(v['details'], options, goals, priority) for v in compact['compatible']]
        assert resolved == full['options']
        for v, row in zip(compact['compatible'], resolved, strict=True):
            for a, item in v['weights'].items():
                original = row['current_scope']['weights'][a]
                assert item['weight'] == original['weight'] and item['n'] == original['n']
                assert item['pass'] + item['fail'] + item['unknown'] == item['n']
        one = resolved[:1]
        audit = [view.expand(v['details'], options, goals, priority, True) for v in compact['compatible'][:1]]
        rejection = False
        if options:
            try:
                view.expand('0' * 64 + '/' + options[0], options, goals, priority)
            except ValueError:
                rejection = True
            assert rejection
        excluded = [a for a in PROFILES if a not in options]
        if excluded:
            try:
                view.expand(view.handle(excluded[0]), options, goals, priority)
            except ValueError:
                pass
            else:
                raise AssertionError('Excluded handle resolved')
        fields = {'questions': questions, 'exclusions': exclusions, 'requested_attributes': goals}
        sizes = {'full': bytesize(fields | full), 'compact': bytesize(fields | compact),
                 'after_one': bytesize(fields | compact) + sum(bytesize(x) for x in one),
                 'after_all': bytesize(fields | compact) + sum(bytesize(x) for x in resolved),
                 'additional_one_audit': sum(bytesize(x) for x in audit)}
        records.append({'task': name, 'case': case, 'fields': fields, 'compatible': options, 'full': full,
                        'initial': compact, 'expanded_options': resolved, 'one_audit': audit,
                        'size_bytes': sizes, 'wrong_source_rejected': rejection})
    core = Path(view.pl.__file__).parent / 'model.py'
    dump(output, {'tasks': records, 'prediloom_core_sha256': digest(core), 'models_run': 0,
                  'compatible_occurrences': sum(len(c['compatible']) for c in records),
                  'size_bytes': {label: sum(row['size_bytes'][label] for row in records)
                                 for label in records[0]['size_bytes']}})


def standalone(prediloom, plugin, case, form, output, expand):
    root = CR06 / 'results'
    binding = read(root / 'sources.json')[case]
    opts = RequirementView(prediloom, plugin, binding, read(root / binding['matrix']))
    questions, excluded, goals, priority = parse_form(read(form))
    priorities = list(priority.items())
    compatible, _, compact = opts.requests(questions, excluded, goals, priorities)
    result = opts.expand(expand, compatible, goals, priorities, True) if expand else compact
    dump(output, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('prediloom', type=Path)
    parser.add_argument('plugin', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case')
    parser.add_argument('--form', type=Path)
    parser.add_argument('--expand')
    args = parser.parse_args()
    if args.case and args.form:
        standalone(args.prediloom, args.plugin, args.case, args.form, args.output, args.expand)
    elif not (args.case or args.form or args.expand):
        protocol(args.prediloom, args.plugin, args.output)
    else:
        parser.error('Supply both --case and --form to run or expand an individual request.')
