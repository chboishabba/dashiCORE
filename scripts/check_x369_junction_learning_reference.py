"""Independent exact network oracle. No GPU or Rust acceptance.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
"""
from collections import defaultdict
from itertools import product
import random

D = range(3)

def restrict(rows, q, y):
    a = list(q) + [y]
    k = len(q)
    for p, r in rows:
        c = a[p]
        a = [(x-c*z) % 3 for x,z in zip(a,r)]
    p = next((i for i in range(k) if a[i]), None)
    if p is None:
        return rows if not a[-1] else None
    a = tuple(x*a[p] % 3 for x in a)
    return tuple(sorted([(i,tuple((x-r[p]*z) % 3 for x,z in zip(r,a))) for i,r in rows]+[(p,a)]))

def val(a, assignment):
    return assignment[a] if isinstance(a,str) else a

def scope(atoms):
    return tuple(sorted(set(a for a in atoms if isinstance(a,str))))

def sparse(blocks, labels):
    # All local bases in this independent oracle are linear.
    factors = []
    rows = work = peak = 0
    for k, eq in blocks:
        s = scope(a for ins,out in eq for a in (*ins,out))
        front = [({},())]
        rows += 1
        peak = max(peak,len(s))
        for ins,out in eq:
            nxt = []
            for a,r in front:
                free = scope(x for x in (*ins,out) if x not in a)
                for v in product(D,repeat=len(free)):
                    work += 1
                    z = a | dict(zip(free,v))
                    rr = restrict(r,[val(x,z) for x in ins],val(out,z))
                    if rr is not None:
                        nxt.append((z,rr))
                        rows += 1
            front = nxt
        tab = {tuple(a[x] for x in s):(0,3**(k-len(r))) for a,r in front}
        assert len(tab) == len(front)
        factors.append((s,tab))
    for terms,target,penalty in labels:
        s = scope(x for _,x in terms)
        tab = {}
        for v in product(D,repeat=len(s)):
            work += 1
            a = dict(zip(s,v))
            ok = sum(c*val(x,a) for c,x in terms)%3 == target
            if ok or penalty is not None:
                tab[v] = (0 if ok else penalty,1)
                rows += 1
        factors.append((s,tab))
        peak = max(peak,len(s))
    todo = set(x for s,t in factors for x in s)
    while todo:
        _,v = min((len(set(x for s,t in factors if v in s for x in s)),v) for v in todo)
        bucket = sorted([(s,t) for s,t in factors if v in s],key=lambda f:len(f[1]))
        factors = [(s,t) for s,t in factors if v not in s]
        s,t = bucket[0]
        for r,u in bucket[1:]:
            shared = tuple(x for x in s if x in r)
            full = tuple(sorted(set(s)|set(r)))
            idx = defaultdict(list)
            tab = {}
            for key,score in u.items():
                work += 1
                idx[tuple(key[r.index(x)] for x in shared)].append((key,score))
            for key,(l,c) in t.items():
                work += 1
                for k,(m,d) in idx[tuple(key[s.index(x)] for x in shared)]:
                    work += 1
                    rows += 1
                    q = tuple(key[s.index(x)] if x in s else k[r.index(x)] for x in full)
                    assert q not in tab
                    tab[q] = (l+m,c*d)
            s,t = full,tab
        peak = max(peak,len(s))
        pos = s.index(v)
        sep = tuple(x for x in s if x!=v)
        tab = {}
        for k,(l,c) in t.items():
            work += 1
            q = k[:pos]+k[pos+1:]
            best = tab.get(q)
            if best is None:
                rows += 1
                tab[q] = (l,c)
            elif l < best[0]:
                tab[q] = (l,c)
            elif l == best[0]:
                tab[q] = (l,best[1]+c)
        factors.append((sep,tab))
        todo.remove(v)
    loss,count = 0,1
    for s,t in factors:
        if () not in t:
            return None,(rows,work,peak)
        l,c = t[()]
        loss += l
        count *= c
    return (loss,count),(rows,work,peak)

def unroll(w,n,episodes,neighbor=True):
    blocks = [(2 if ft==0 and neighbor else 1,[]) for e in range(n) for ft in range(2) for i in range(w)]
    labels = []
    fresh = 0
    nodes = {():([[0]*w for e in range(n)],[[0]*w for e in range(n)],{})}
    for steps,ls in episodes:
        parent = ()
        for t,(x,sel) in enumerate(steps):
            key = parent+((tuple(x),tuple(sel)),)
            if key not in nodes:
                h = nodes[parent][1]
                ys = {}
                for e in sel:
                    y = [f'v{fresh+i:04}' for i in range(w)]
                    fresh += w
                    ys[e] = y
                    for i in range(w):
                        ins = (x[(i+1)%w],h[e][(i+1)%w]) if neighbor else (x[(i+1)%w],)
                        blocks[2*e*w+i][1].append((ins,y[i]))
                nodes[key] = (h,None,ys)
            h,z,ys = nodes[key]
            if t+1<len(steps) and z is None:
                z = [q[:] for q in h]
                for e in sel:
                    new = [f'v{fresh+i:04}' for i in range(w)]
                    fresh += w
                    for i in range(w):
                        blocks[(2*e+1)*w+i][1].append(((ys[e][i],),new[i]))
                    z[e] = new
                nodes[key] = (h,z,ys)
            parent = key
        labels.extend(([(c,ys[e][i]) for c,e,i in terms],target,p) for terms,target,p in ls)
    return blocks,labels,fresh

def brute(w,n,episodes,neighbor=True):
    nc = 2 if neighbor else 1
    k = w*n*(nc+1)
    best = None
    for co in product(D,repeat=k):
        loss,ok = 0,True
        for steps,ls in episodes:
            h = [[0]*w for e in range(n)]
            for x,sel in steps:
                ys = {}
                for e in sel:
                    base = e*w*(nc+1)
                    y = [(co[base+nc*i]*x[(i+1)%w]+(co[base+nc*i+1]*h[e][(i+1)%w] if neighbor else 0))%3 for i in range(w)]
                    h[e] = [co[base+nc*w+i]*y[i]%3 for i in range(w)]
                    ys[e] = y
            for terms,target,p in ls:
                if sum(c*ys[e][i] for c,e,i in terms)%3 != target:
                    if p is None:
                        ok = False
                        break
                    loss += p
            if not ok:
                break
        if ok:
            if best is None or loss<best[0]:
                best = (loss,1)
            elif loss==best[0]:
                best = (loss,best[1]+1)
    return best

def run():
    def ep(x,y,p):
        return ([(x,[0,1])],[([(1,0,0),(1,1,1)],y,p)])
    episodes = [ep([0,1],1,None),ep([1,0],2,None),ep([1,1],0,3),ep([1,1],1,1)]
    b,l,_ = unroll(2,2,episodes,False)
    assert sparse(b,l)[0] == brute(2,2,episodes,False) == (1,729)
    rng = random.Random(913)
    total = work = peak = removed = 0
    for trial in range(40):
        w = 1 if trial<32 else 2
        n = 2 if w==1 else 1
        neighbor = bool(trial%2)
        episodes = []
        for _ in range(1+trial%3):
            steps = []
            for _ in range(1+rng.randrange(3)):
                sel = [e for e in range(n) if rng.randrange(2)] or [rng.randrange(n)]
                steps.append(([rng.randrange(3) for _ in range(w)],sel))
            ls = []
            for _ in range(1+rng.randrange(2)):
                terms = [(rng.choice([1,2]),e,rng.randrange(w)) for e in steps[-1][1]]
                ls.append((terms,rng.randrange(3),rng.choice([None,1,2,4])))
            episodes.append((steps,ls))
        b,l,num = unroll(w,n,episodes,neighbor)
        s,stats = sparse(b,l)
        assert s == brute(w,n,episodes,neighbor)
        total += stats[0]
        work += stats[1]
        peak = max(peak,stats[2])
        removed += sum(len(sel)*w*(1+(i+1<len(steps))) for steps,ls in episodes for i,(x,sel) in enumerate(steps))-num
    assert (total,work,peak,removed) == (21831,54505,12,16)
    print('random',40,total,work,peak,removed)
    # Existing original mod3 task order, eight train pairs, p22 held out.
    episodes = [([([a],[0]),([b],[0])],[([(1,0,0)],(a+b)%3,None)]) for a,b in product(D,repeat=2) if (a,b)!=(2,2)]
    b,l,num = unroll(1,1,episodes,True)
    assert sparse(b,l)[0] == brute(1,1,episodes,True) == (0,2)
    for y in D:
        q = episodes+[([([2],[0]),([2],[0])],[([(1,0,0)],y,None)])]
        b,l,_ = unroll(1,1,q,True)
        assert sparse(b,l)[0] == ((0,2) if y==1 else None)
    assert num == 14
    short = ([([1],[0])],[([(1,0,0)],1,None)])
    long = ([([1],[0]),([0],[0])],[([(1,0,0)],1,None)])
    b,l,num = unroll(1,1,[short,long,short,long],True)
    assert num==3 and sparse(b,l)[0]==(0,2)
    print('registered mod3: heldout forced; shared prefix: 3 trace variables')
if __name__ == '__main__':
    run()
