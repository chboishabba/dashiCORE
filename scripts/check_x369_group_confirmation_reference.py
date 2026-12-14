"""Independent weighted group-confirmation and 64-lane reduction reference."""
from collections import defaultdict
from random import Random

NIL = 2**32 - 1


def direct(rows, feature, leaf, target, parent):
    bank, digit = feature
    groups = defaultdict(lambda: [0, 0, 0])
    for banks, base, y, group, n in rows:
        if banks[bank] == NIL or banks[bank] // 3**digit % 3 != leaf:
            continue
        base = base if parent is None else parent
        score = groups[group]
        for _ in range(n):
            if base != target:
                score[0] += target == y
                score[1] += base == y
                score[2] += 1
    return dict(groups)


def device(rows, feature, leaf, target, parent):
    bank, digit = feature
    groups = defaultdict(list)
    for banks, base, y, group, n in rows:
        if banks[bank] != NIL and banks[bank] // 3**digit % 3 == leaf:
            groups[group].append((banks, base if parent is None else parent, y, n))
    out = {}
    leaves = [NIL] * 3
    leaves[leaf] = target
    for group, rs in sorted(groups.items()):
        lanes = [[0, 0, 0] for _ in range(64)]
        for i, (banks, base, y, n) in enumerate(rs):
            a = banks[bank]
            for _ in range(digit):
                a //= 3
            candidate = leaves[a % 3]
            if candidate == NIL or candidate == base:
                continue
            lane = lanes[i % 64]
            lane[0] += n * (candidate == y)
            lane[1] += n * (base == y)
            lane[2] += n
        for step in (32, 16, 8, 4, 2, 1):
            for i in range(step):
                lanes[i] = [x + y for x, y in zip(lanes[i], lanes[i + step])]
        out[group] = lanes[0]
    return out


def admit(groups):
    g, l, d = [sum(row[i] for row in groups.values()) for i in range(3)]
    p = sum(row[0] > row[1] for row in groups.values())
    n = sum(row[0] < row[1] for row in groups.values())
    return d >= 8 and g > l and p >= 2 and p > n


def run():
    rng = Random(36920261214)
    cases = group_checks = dual_checks = 0
    for vocab, digits in ((81, 4), (2048, 7), (65536, 11)):
        for _ in range(32):
            rows = []
            for _ in range(160):
                banks = tuple(NIL if rng.randrange(5) == 0 else b + 3*rng.randrange((vocab-1-b)//3+1) for b in range(3))
                rows.append((banks, rng.randrange(8), rng.randrange(8), 1+5*rng.randrange(8), rng.randrange(1, 12)))
            for b in range(3):
                for j in range(digits):
                    for leaf in range(3):
                        target, parent = rng.randrange(8), rng.randrange(8)
                        decisions = []
                        for base in (None, parent):
                            expected = direct(rows, (b, j), leaf, target, base)
                            got = device(rows, (b, j), leaf, target, base)
                            assert expected == got
                            assert admit(expected) == admit(got)
                            group_checks += len(got)
                            cases += 1
                            decisions.append((admit(expected), admit(got)))
                        assert (decisions[0][0] and decisions[1][0]) == (decisions[0][1] and decisions[1][1])
                        dual_checks += 1
    assert not admit({1: [100, 0, 100]})
    assert not admit({1: [10, 0, 10], 6: [10, 0, 10], 11: [0, 1, 1], 16: [0, 1, 1]})
    assert admit({1: [4, 0, 4], 6: [4, 0, 4]})
    rows = [((0, 1, 2), 0, 1, 1, 1_999_999), ((0, 1, 2), 0, 0, 1, 1)]
    assert device(rows, (0, 0), 0, 1, None) == {1: [1_999_999, 1, 2_000_000]}
    print(f'group confirmation cases={cases}; exact group scores={group_checks}; dual-baseline cases={dual_checks}; refusal and 2M mass controls=PASS')


if __name__ == '__main__':
    run()
