"""Independent histogram/affected-fibre oracle; no Rust or GPU execution."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from random import Random

NIL = 2**32-1


def mode(c):
    return min(c, key=lambda x: (-c[x], x))


def feature_value(h, f):
    kind, a, b = f
    def digit(x, j):
        return 3 if x == NIL else x//3**j % 3
    if kind == 0:
        return h[a]
    if kind == 1:
        return digit(h[a], b)
    return digit(h[2], a)+4*digit(h[3], b)


def features(vocab):
    d = 1
    while 3**d < vocab:
        d += 1
    return [(k, a, b) for a in range(2, 8) for k, b in [(0, 0)]+[(1, j) for j in range(d)]] + [(2, a, b) for a in range(d) for b in range(d)]


def histogram(rows, f):
    out = defaultdict(Counter)
    for h, y, g, n in rows:
        out[feature_value(h, f)][y] += n
    return dict(out)


def gpu_cell(rows, key, target):
    lanes = [[0, 0, 0] for _ in range(64)]
    for i, (k, y, n) in enumerate(rows):
        if k == key:
            lanes[i%64][0] += n*(y == target)
            lanes[i%64][2] += n
    for step in (32, 16, 8, 4, 2, 1):
        for i in range(step):
            lanes[i] = [a+b for a, b in zip(lanes[i], lanes[i+step])]
    return tuple(lanes[0])


def hist_targets(rows):
    c = Counter()
    for h, y, g, n in rows:
        c[y] += n
    return c


def predict(c, key, base):
    b = c.get(key, {})
    return mode(b) if sum(b.values()) >= 2 else base


def fibre(rows, fs):
    all_counts = hist_targets(rows)
    fit = [r for r in rows if r[2]%4 != 0]
    val = [r for r in rows if r[2]%4 == 0]
    fc = hist_targets(fit)
    vn = sum(r[3] for r in val)
    h = rows[0][0]
    suffix = defaultdict(Counter)
    for h0, y, _, n in rows:
        seen = set()
        for length in (3, 4, 8):
            k = h0[:length]+(NIL,)*(8-length)
            if k[2] != NIL and k not in seen:
                suffix[k][y] += n
                seen.add(k)
    suffix = {k: (mode(c), sum(c.values())) for k, c in suffix.items() if sum(c.values()) >= 2}
    audit = (0, 0, 0, 0)
    chosen = None
    if h[1] != NIL and len({r[2] for r in fit}) >= 2 and sum(fc.values()) >= 16 and vn >= 8:
        base = mode(fc)
        base_hits = sum(n for _, y, _, n in val if y == base)
        best_hits, best_gain = base_hits, 0
        for f in fs:
            c = histogram(fit, f)
            gain = sum(max(v.values()) for v in c.values())-max(fc.values())
            if not gain:
                continue
            hits = sum(n for h0, y, _, n in val if predict(c, feature_value(h0, f), base) == y)
            if hits > best_hits:
                best_hits, best_gain, chosen = hits, gain, f
        audit = (best_gain, vn, base_hits, best_hits)
    return mode(all_counts), suffix, None if chosen is None else (chosen, histogram(rows, chosen)), audit


def key(r):
    return (r[0][1], r[0][0])


def group(rows):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def marginals(rows):
    one = defaultdict(Counter)
    for h, y, _, n in rows:
        one[h[0]][y] += n
    return hist_targets(rows), dict(one), {r[2] for r in rows}, sum(r[3] for r in rows)


def merge_marginals(a, b):
    return (a[0]+b[0], {k: a[1].get(k, Counter())+b[1].get(k, Counter()) for k in a[1].keys()|b[1].keys()}, a[2]|b[2], a[3]+b[3])


def canonical(fibres, stats):
    c, one, groups, mass = stats
    audits = tuple(sum(r[3][i] for r in fibres.values()) for i in range(4))
    return (mode(c), {k: mode(v) for k, v in one.items()}, fibres, audits, len([g for g in groups if g%4]), len([g for g in groups if not g%4]), mass)


def range_rows(rows, k):
    # Rust EventObs starts with latest then previous, followed by history tail.
    index = sorted(rows)
    lo = (k[1], k[0])+(0,)*6
    hi = (k[1], k[0])+(NIL,)*6
    return index[bisect_left(index, (lo, 0, 0, 0)):bisect_right(index, (hi, NIL, NIL, NIL))]


def run():
    rng = Random(36914)
    hist_checks = fibre_checks = reused = changed = range_checks = 0
    for vocab in (9, 81, 65536):
        fs = features(vocab)
        for trial in range(12):
            old, delta = [], []
            for g in range(32):
                dest = old if g < 20 else delta
                # Four untouched pairs, two overlapping and one new pair.
                pairs = range(6) if g < 20 else (0, 1, 6)
                for p in pairs:
                    for _ in range(9):
                        tail = tuple(rng.randrange(min(vocab, 9)) for _ in range(6))
                        if rng.randrange(5) == 0:
                            tail = tail[:2]+(NIL,)*4
                        h = (p, (p+1)%vocab)+tail
                        y = (tail[0]+trial+int(g>=20))%vocab
                        dest.append((h, y, g, rng.randrange(1, 5)))
                dest.append(((0,)+(NIL,)*7, rng.randrange(4), g, 2))
            for role in (lambda g: True, lambda g: g%5 >= 2, lambda g: g%5 != 0):
                a, b = ([r for r in rows if role(r[2])] for rows in (old, delta))
                ga, gb, gf = group(a), group(b), group(a+b)
                fa = {k: fibre(v, fs) for k, v in ga.items()}
                full = {k: fibre(v, fs) for k, v in gf.items()}
                local = dict(fa)
                for k, v in gb.items():
                    ar = range_rows(a, k)
                    assert sorted(ar) == sorted(ga.get(k, []))
                    range_checks += 1
                    local[k] = fibre(ar+v, fs)
                    changed += k in fa and local[k] != fa[k]
                assert canonical(local, merge_marginals(marginals(a), marginals(b))) == canonical(full, marginals(a+b))
                assert all(local[k] is fa[k] for k in fa.keys()-gb.keys())
                reused += len(fa.keys()-gb.keys())
                fibre_checks += len(full)
            sample = old[:180]
            for f in fs:
                projected = [(feature_value(h, f), y, n) for h, y, _, n in sample]
                for k, c in histogram(sample, f).items():
                    for y, n in c.items():
                        assert gpu_cell(projected, k, y) == (n, 0, sum(c.values()))
                        hist_checks += 1
    assert gpu_cell([(NIL, 65535, 1_999_999), (NIL, 0, 1)], NIL, 65535) == (1_999_999, 0, 2_000_000)
    assert changed and reused
    print(f'histogram cells={hist_checks}; exact model fibres={fibre_checks}; range queries={range_checks}; untouched fibres={reused}; changed existing fibres={changed}; 2M mass=PASS')


if __name__ == '__main__':
    run()
