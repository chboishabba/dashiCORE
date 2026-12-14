"""Independent finite references for the integrated causal learner.
No Rust/GPU execution, no original corpus data and no statistical claims.
"""
from collections import Counter
from itertools import product
import random
import struct

NIL = 0xffffffff
H = 8
RNG = random.Random(369)


def scalar_advance(h, banks, x, live):
    old = h[-1]
    if old != NIL and live & (1 << (old % 3)):
        banks[old % 3] = old
    h[:] = [x] + h[:-1]


def code(x, d):
    if x == NIL:
        return (0, 0)
    s = p = 1 << d
    for i in range(d):
        x, r = divmod(x, 3)
        s |= (r != 1) << i
        p |= (r == 2) << i
    return s, p


def decode(w, d):
    if not w[1] & (1 << d):
        return NIL
    return sum((1 if not w[0] & (1 << i) else 2 if w[1] & (1 << i) else 0) * 3**i for i in range(d))


def pack(slots, d):
    words = [[0, 0] for _ in range(12)]
    for i, slot in enumerate(slots):
        for j in range(d + 1):
            at = i * (d + 1) + j
            for k in range(2):
                words[at // 32][k] |= ((slot[k] >> j) & 1) << (at % 32)
    return tuple(tuple(w) for w in words)


def packed_advance(slots, x, d, live):
    old = decode(slots[7], d)
    if old != NIL and live & (1 << (old % 3)):
        slots[8 + old % 3] = slots[7]
    slots[:8] = [code(x, d)] + slots[:7]


def digit(x, i):
    return 3 if x == NIL else x // 3**i % 3


def readleaf(bank, i, leaves, mem, base):
    v = digit(mem[bank], i)
    return base if v == 3 or leaves[v] is None else leaves[v]


def test_transition():
    states = selectors = reopens = 0
    for d, vocab in [(4, 81), (7, 2048), (11, 65536)]:
        for live in range(8):
            h, mem = [NIL]*8, [NIL]*3
            slots = [(0, 0)]*11
            for t in range(256):
                x = RNG.randrange(vocab)
                scalar_advance(h, mem, x, live)
                packed_advance(slots, x, d, live)
                assert [decode(v, d) for v in slots] == h + mem
                assert pack(slots, d) == pack([code(v, d) for v in h + mem], d)
                states += 1
                # Actual root/fusion policy plus nested leaf: exercise
                # both missing and present slots; compare with packed digits.
                b0, b1 = RNG.randrange(3), RNG.randrange(3)
                j0, j1 = RNG.randrange(d), RNG.randrange(d)
                suffix, fusion = RNG.randrange(vocab), RNG.randrange(vocab)
                roots = [RNG.choice([None, RNG.randrange(vocab)]) for _ in range(3)]
                child = [RNG.choice([None, RNG.randrange(vocab)]) for _ in range(3)]
                branch = RNG.randrange(3)
                event = readleaf(b0, j0, roots, mem, suffix)
                w = fusion if event == suffix else event
                expected = readleaf(b1, j1, child, mem, w) if digit(mem[b0], j0) == branch else w
                def pd(b, j):
                    s, p = slots[8 + b]
                    return 3 if not p & (1 << d) else 1 if not s & (1 << j) else 2 if p & (1 << j) else 0
                u, v = pd(b0, j0), pd(b1, j1)
                e = roots[u] if u < 3 and roots[u] is not None else suffix
                y = fusion if e == suffix else e
                if u == branch and v < 3 and child[v] is not None:
                    y = child[v]
                assert y == expected
                selectors += 1
                if t % 16 == 15:
                    raw = b''.join(struct.pack('<II', *w) for w in pack(slots, d))
                    words = struct.unpack('<24I', raw)
                    restored = []
                    for i in range(11):
                        pair = [0, 0]
                        for j in range(d+1):
                            at = i*(d+1)+j
                            for k in range(2):
                                pair[k] |= ((words[2*(at//32)+k] >> (at%32)) & 1) << j
                        restored.append(tuple(pair))
                    slots = restored
                    assert [decode(v,d) for v in slots] == h + mem
                    reopens += 1
    return states, selectors, reopens


def test_ledger():
    cases = 0
    def evidence(rows):
        counts = Counter()
        for g, xs in rows:
            h, mem = [NIL]*8, [NIL]*3
            for x, y in zip(xs, xs[1:]):
                scalar_advance(h, mem, x, 7)
                counts[tuple(h+mem+[y,g])] += 1
        return counts
    def snapshot(c):
        return b''.join(struct.pack('<14I', *k, c[k]) for k in sorted(c))
    for _ in range(128):
        rows = [(g, [RNG.randrange(81) for _ in range(16)]) for g in range(12) for _ in range(3)]
        a = evidence([r for r in rows if r[0] < 6]); b = evidence([r for r in rows if r[0] >= 6])
        assert {k[-1] for k in a}.isdisjoint(k[-1] for k in b)
        assert snapshot(a+b) == snapshot(b+a) == snapshot(evidence(rows))
        assert sum((a+b).values()) == len(rows)*15
        cases += 1
    return cases


def test_signed():
    cases = 0
    for s,e,f,r,y in product(range(4),repeat=5):
        w = e if e != s else f
        gain = lambda a,b: int(b==y)-int(a==y)
        assert gain(s,w)==gain(s,e)+(gain(s,f) if e==s else 0)
        assert gain(s,r)==gain(s,w)+gain(w,r)
        cases += 1
    return cases

if __name__ == '__main__':
    print('packed states, nested selectors, byte reopens:', test_transition())
    print('exact disjoint ledger unions:', test_ledger())
    print('signed composition cases:', test_signed())
