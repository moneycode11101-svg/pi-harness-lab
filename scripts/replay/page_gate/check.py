"""CPU-only checks of the archived totals, cut timing and one routing mutation."""
import ast
import copy
import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from scenario import worlds

FIELDS = 'fresh read output requests tools folds peak end mem cold lookups injected fallback extra overhead older responsive'.split()
LIMIT = 240000


def read(name):
    return json.loads((ROOT / name).read_bytes())


def cost(row):
    return row[0] + row[2] + row[14]


def audit(raw, report, selected):
    index = raw['mapping']
    assert {k: raw['policies'][i] for k, i in index.items()} == selected
    result = {}
    assert raw['tapes'].keys() == report['sets'].keys()
    for name, tape in raw['tapes'].items():
        pi, lazy = (tape[index[k]] for k in ('pi', 'instant'))
        n = len(pi)
        for key, i in index.items():
            s = report['sets'][name]['summary'][key]
            assert len(tape[i]) == n == s['n']
            assert s['totals'] == dict(zip(FIELDS, map(sum, zip(*tape[i]))))
            assert math.isclose(s['ratio'], sum(map(cost, tape[i])) / sum(map(cost, pi)))
        for a, b in zip(pi, lazy):
            assert a[2:6] == b[2:6] and b[6] <= a[6] and b[16] == 0
            assert cost(b) <= cost(a) and cost(b) + b[1] <= cost(a) + a[1]
        group = result.setdefault(name.split('-')[-1], dict(pairs=0, cuts=0, no_cuts=0, wins=0))
        if name.endswith('-1000'):
            assert sum(a[5] == 0 for a in pi) == 24
        group['pairs'] += n
        group['cuts'] += sum(a[5] for a in pi)
        group['no_cuts'] += sum(a[5] == 0 for a in pi)
        group['wins'] += sum(cost(b) < cost(a) for a, b in zip(pi, lazy))
    assert sum(g['pairs'] for g in result.values()) == report['ceiling_tests']
    return result


def compare(tape, index, name, ppm=0):
    pi, lazy = (tape[index[k]] for k in ('pi', name))
    left = list(map(cost, pi))
    right = [cost(b) + b[1] * ppm // 1000000 for b in lazy]
    return dict(pi=sum(left), candidate=sum(right), ratio=sum(right) / sum(left),
                wins=sum(x > y for x, y in zip(left, right)),
                losses=sum(x < y for x, y in zip(left, right)), schedules=len(pi))


def replay(rows, w, live_cut=False):
    """Request-level replay restricted to quiet, instant. All cached prefixes exceed 1024."""
    source = [e for r in rows[:10] for e in r['events']]
    base = sum(source[0][:2])
    current = shadow = sum(source[-1][:2])
    assert base >= 1027
    fresh, reads, outputs = map(sum, zip(*source))
    calls = len(source)
    peak = current
    bound = cuts = loads = pages = extra = older = early = lookup_cache = first_cache = 0
    deltas, seen = [], set()
    card = lambda n: (n * 371 + 9) // 10
    for j, b in enumerate(w['seq'][1:], 1):
        cut = j > 2 and (current if live_cut else shadow) >= LIMIT
        if cut:
            cuts += 1
            early += int(current < LIMIT)
            bound = j - 2
            current = base + sum(deltas[-2:])
            shadow = current + card(bound)
            seen.clear()
        needed = {x for x in w['refs'][j][::2] if x < bound}
        new = needed - seen
        older += bool(needed)
        charge = sum(card(x + 1) - card(x) for x in new)
        seen.update(new)
        pages += len(new)
        extra += charge
        start = current
        events = [e for r in rows[b * 10:b * 10 + 10] for e in r['events']]
        for i, (f, _, o) in enumerate(events):
            cached = 0 if cut and i == 0 else current - 3
            current += (f - 3) * w['scale']
            if i == len(events) - 1 and charge:
                current += charge
                lookup_cache += cached
                if not loads:
                    first_cache = cached
                loads += 1
            fresh += current - cached
            reads += cached
            calls += 1
            outputs += o
        peak = max(peak, current)
        deltas.append(current - start - charge)
        shadow += deltas[-1]
    row = [fresh, reads, outputs, calls, sum(r['tools'] for r in rows[:10]) +
           sum(sum(r['tools'] for r in rows[b * 10:b * 10 + 10]) for b in w['seq'][1:]),
           cuts, peak, current, 0, cuts + 1, loads, pages, 0, extra, 0, older, 0]
    return row, early, first_cache, lookup_cache, bound, seen


def mutation(data, world, expected, state):
    # Only the original numeric oracle is needed. Avoid importing accelerator and search code.
    node = next(n for n in ast.parse((ROOT / 'pages.py').read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'oracle')
    namespace = dict(math=math, FIELDS=FIELDS)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'pages.py', 'exec'), namespace)
    oracle = namespace['oracle']
    truth = copy.deepcopy(world)
    truth.update(rates=[0, 371, 12, 5, 0], reset=[0] * 1000, missing_id=[0] * 1000)
    routed = copy.deepcopy(truth)
    assert truth['refs'][-1] == [752, 0, 996, 1]
    routed['refs'][-1][0] = 2
    policy = (1, 0, 0, 0, 0)
    assert oracle(data, truth, policy) == oracle(data, routed, policy) == expected
    wrong = replay(data['long']['pi']['rows'], routed)
    assert wrong[0] == expected and wrong[4] == state[4] == 973
    assert state[5] - wrong[5] == {752} and wrong[5] - state[5] == {2}
    return dict(schedule_zero_based=1, block_zero_based=999, archive_end_exclusive=wrong[4],
                correct_page=752, substituted_page=2, true_page_absent=True,
                original_oracle_passes=True, unchanged_fields=len(expected))


def main():
    data = read('numeric.json')
    raw, report, selected = (read('archive4/' + f + '.json') for f in ('raw', 'report', 'selected'))
    rows = data['long']['pi']['rows']
    events = [e for r in rows for e in r['events']]
    observed = dict(turns=len(rows), calls=len(events), peak=max(f + c for f, c, _ in events),
                    resumes=sum(r['resume'] for r in rows), strict=sum(r['strict'] for r in rows),
                    threshold=LIMIT, threshold_hits=sum(f + c >= LIMIT for f, c, _ in events))
    checked = audit(raw, report, selected)
    quiet = raw['tapes']['quiet-10000']
    idx = raw['mapping']
    pairs = worlds(data, 1000, 'drift', 32, report['sets']['quiet-10000']['seed'])
    fixed = [replay(rows, w) for w in pairs]
    assert [v[0] for v in fixed] == quiet[idx['instant']]
    live = [replay(rows, w, True)[0] for w in pairs]
    pi = quiet[idx['pi']]
    baseline = sum(map(cost, pi))
    saved = baseline - sum(cost(v[0]) for v in fixed)
    reads = sum(v[0][1] for v in fixed)
    first = [cost(v[0]) + v[2] for v in fixed]
    stress = dict(read_tokens=reads, saved=saved, additional_miss_break_even_ppm=saved * 1e6 / reads,
                  additional_miss_ppm={n: compare(quiet, idx, 'instant', n) for n in (0, 50, 100, 200)},
                  lookups=sum(v[0][10] for v in fixed),
                  first_lookup_cold_once=dict(ratio=sum(first) / baseline,
                    losses=sum(c > cost(a) for c, a in zip(first, pi))),
                  lookup_prefix_tokens=sum(v[3] for v in fixed),
                  cold_lookup_probability_break_even=saved / sum(v[3] for v in fixed))
    witness = max(range(len(pi)), key=lambda i: live[i][6] - pi[i][6])
    cut = dict(paired_cuts=sum(v[0][5] for v in fixed), before_actual_threshold=sum(v[1] for v in fixed),
               live_cuts=sum(v[5] for v in live), live_peak=max(v[6] for v in live),
               live_peak_exceeds_pi=sum(v[6] > a[6] for v, a in zip(live, pi)),
               largest_peak_excess=dict(schedule_zero_based=witness, pi=pi[witness][6],
                                        paired=fixed[witness][0][6], live=live[witness][6]),
               live_net_ratio=sum(map(cost, live)) / baseline,
               paired_gross_ratio=sum(cost(v[0]) + v[0][1] for v in fixed) / sum(cost(a) + a[1] for a in pi),
               live_gross_ratio=sum(cost(v) + v[1] for v in live) / sum(cost(a) + a[1] for a in pi))
    result = dict(measured_pi=observed, archived_pairs=checked, quiet_10000_cache=stress,
                  quiet_10000_cuts=cut, quiet_10000_address=mutation(data, pairs[1], fixed[1][0], fixed[1]),
                  surprise_1000={k: compare(raw['tapes']['surprise-1000'], idx, k)
                                 for k in ('instant', 'mean5', 'robust5')})
    (OUT / 'numbers.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
