"""Independent exact reference for parallel support and demanded task credit.
No native compilation, SLR authority, corpus quality or GPU execution.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
"""
from itertools import product
from random import Random

T=(-1,0,1)
def bal(x):return (x+1)%3-1

def encode(s):
    if s is None:return (0,0,0,0,0)
    p,n,a=s
    return (p-n,1,p,n,a)

def decode(v):
    z,p,b,n,a=v
    if any(x not in (0,1) for x in v[1:]):raise ValueError('flags')
    if not p and (b or n or a):raise ValueError('missing')
    s=(b,n,a) if p else None
    if encode(s)!=v:raise ValueError('projection')
    return s

def support_check():
    states=[None,*product((0,1),repeat=3)]
    code={encode(s) for s in states};assert len(code)==9
    accepted=0
    for v in product(T,repeat=5):
        try:s=decode(v)
        except ValueError:
            assert v not in code
        else:
            assert v in code and encode(s)==v
            accepted+=1
    assert accepted==9
    print('support frame patterns',3**5,'canonical states',accepted,'refused',3**5-accepted)

def closure(parents,roots):
    need=set(roots)
    for i in reversed(range(len(parents))):
        if i in need:need.update(parents[i])
    return need

def graph_check():
    rng=Random(369);members=list(product(T,repeat=3));checks=0
    for _ in range(300):
        # A small causal trace with fixed original coefficient addresses.
        nodes=[]
        for i in range(rng.randint(6,15)):
            parents=tuple(sorted(set(rng.randrange(i) for _ in range(rng.randrange(3))))) if i else ()
            nodes.append((parents,rng.randrange(3),rng.choice(T)))
        labels=[(rng.randrange(len(nodes)),rng.choice(T),rng.choice([None,1,2,3])) for _ in range(3)]
        keep=closure([x[0] for x in nodes],[i for i,_,_ in labels])
        def cost(c,keep):
            trace={}
            for i,(ps,owner,bias) in enumerate(nodes):
                if i in keep:
                    trace[i]=bal(c[owner]*(1+sum(trace[j] for j in ps))+bias)
            loss=0
            for i,y,w in labels:
                if trace[i]!=y:
                    if w is None:return None
                    loss+=w
            return loss
        original=[cost(c,set(range(len(nodes)))) for c in members]
        retained=[cost(c,keep) for c in members]
        assert original==retained
        checks+=len(members)
    print('causal graphs',300,'all-member loss comparisons',checks)

def panel_scope(width,d,steps):
    parents=[]
    def fresh(*deps):
        i=len(parents);parents.append(tuple(x for x in deps if x is not None));return i
    roots=[];h=[None]*width
    for _ in range(steps):
        r=fresh();roots.append(fresh(r))
        cx=[fresh(r) for _ in range(width)]
        ch=[fresh(r,h[i]) for i in range(width)]
        y=[fresh(cx[i%d],cx[d+5*(i%13)+(i//13)%5]) for i in range(width)]
        t=[fresh(ch[i],y[i]) for i in range(width)]
        _oy=[fresh(r,y[i]) for i in range(width)]
        h=[fresh(r,t[i],h[i]) for i in range(width)]
        roots.extend(fresh(h[i]) for i in range(d))
    return len(parents),len(closure(parents,roots))

def panel_check():
    for w in (72,192,384):
        for n in (1,2,4,8,16):
            a,b=panel_scope(w,7,n)
            assert a==(2+6*w+7)*n and b==51*n
            print('panel',w,'steps',n,'constructed',a,'demanded',b)

def context_check():
    # Same lexical coordinate, independently varying signed support.
    # Exact F/T/readout geometry of the one-site reset control.
    fits=0;models=0
    for r in (-1,1):
        for a,b,c,d,t0,t1,e,f in product(T,repeat=8):
            predictions=[]
            for s in (-1,1):
                x=-1;h=0
                v=bal(a+b*r*x+c*r*s+d*(r*x)*(r*s))
                nh=bal(r*(t0*r*h+t1*v))
                predictions.append(bal(e+f*nh))
            fits+=predictions==[-1,0];models+=1
    assert fits>0
    print('same-token two-support contexts',2,'original coefficient members',models,'exact fitting members',fits)


def feedback_check():
    # Actual radix-local F/T/readout formula once output feeds input.
    checks=0
    for r in (-1,1):
        for a,b,c,d,e,f in product(T,repeat=6):
            A=bal(c+d*b*f);B=bal(r*d*a+d*b*e)
            for h in T:
                g=lambda h:bal(A*h+B)
                x=bal(e+f*h);v=bal(a+b*r*x)
                assert bal(r*bal(c*r*h+d*v))==g(h)
                p=g(h);q=p
                for _ in range(6):q=g(q)
                assert p==q
                checks+=1
    assert checks==4374
    print("scalar feedback checks",checks)

def transport_check():
    from math import gcd
    for w,d in [(66,1),(72,7),(192,7),(384,7)]:
        h=[1]+[0]*(w-1);orig=h[:];p=w//gcd(w,d)
        for k in range(1,p+1):
            h=[h[(i+d)%w] for i in range(w)]
            assert (h==orig)==(k==p)
        print("pulse period",w,d,p)
    for n in [1,2,4,8,10,16,32,55]:
        w,d=384,7
        sites={(i+k*d)%w for i in range(d) for k in range(n)}
        support={(i%13,(i//13)%5) for i in sites}
        assert len(sites)==min(w,d*n)
        assert len(support)==min(65,d*n)
        print("history reach",n,len(sites),len(support))

if __name__=='__main__':
    support_check();graph_check();panel_check();context_check();feedback_check();transport_check()
