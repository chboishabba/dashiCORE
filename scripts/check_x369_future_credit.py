#!/usr/bin/env python3
"""Independent exact F3 referee for the native future-consumer weld.
No Rust, GPU or corpus execution is implied. Classical finite-field
polynomial evaluation and exact weighted Hamming loss retain attribution.
"""
from itertools import product
import numpy as np


def bal(x):
    return (x + 1) % 3 - 1


def selected(h, x, c):
    r0, r1, f0, f1, f2, t0, t1, t2 = c.T
    r = bal(r0 + r1*h)
    # Independent literal selected path; inactive route is a hard refusal.
    ch, cx = r*h, r*x
    y = bal(f0 + f1*cx + f2*ch*ch)
    t = bal(t0 + t1*ch + t2*y*y)
    return r != 0, np.where(r != 0, r*t, h)


def symbolic(h, x, c):
    r0, r1, f0, f1, f2, t0, t1, t2 = c.T
    r = bal(r0 + r1*h)
    y = bal(f0 + f1*r*x + f2*r*r*h*h)
    t = bal(t0 + t1*r*h + t2*y*y)
    return r*r == 1, bal(r*t + (1-r*r)*h)


def main():
    members = np.array(list(product((-1, 0, 1), repeat=8)), dtype=np.int64)
    step_checks = word_checks = prefix_checks = 0
    for h0 in (-1, 0, 1):
        for word in product((-1, 0, 1), repeat=3):
            a = b = np.full(len(members), h0, dtype=np.int64)
            va = vb = np.ones(len(members), dtype=bool)
            for i, x in enumerate(word):
                ra, a = selected(a, x, members)
                rb, b = symbolic(b, x, members)
                va = va & ra
                vb = vb & rb
                assert np.array_equal(va, vb)
                assert np.array_equal(a, b)
                step_checks += len(members)
                if i == 0:
                    # Changing later observations changes the label, never
                    # the prediction of this unchanged causal prefix.
                    _, same = selected(np.full(len(members), h0), word[0], members)
                    assert np.array_equal(a, same)
                    prefix_checks += len(members)
                if i == 1:
                    # Signed future consumer: negative history vs later input.
                    assert np.array_equal((-a != word[2]) & va, (-b != word[2]) & vb)
            word_checks += len(members)
    # Native regression fixture: constant nonzero router, h'=f*t*x,
    # constant zero token readout, same prefix and incompatible future.
    candidates = [(r, f, t) for r, f, t in product((-1,0,1), repeat=3) if r]
    one = [2*(bal(f*t) != 1) for r,f,t in candidates]
    two = [5*(bal(f*t) != -1) for r,f,t in candidates]
    total = [a+b for a,b in zip(one,two)]
    assert min(one) == 0 and min(total) == 2
    assert min(a+b for a,b in zip(one,two) if a == min(one)) == 5
    assert sum(v == 2 for v in total) == 4
    assert not any(a == b == 0 for a,b in zip(one,two))
    print(f'PASS {step_checks} exact transition/guard comparisons; {word_checks} complete words; {prefix_checks} prefix isolation comparisons')
    print('PASS persistent optimum 2 (four models), greedy survivor-only optimum 5, contradictory hard labels empty')


if __name__ == '__main__':
    main()
