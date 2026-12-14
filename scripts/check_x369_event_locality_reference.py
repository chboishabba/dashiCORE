"""Independent finite locality check: eligible event suffix and additive audit.
No native or GPU execution, no original corpus inputs.
"""
from collections import Counter, defaultdict
from random import Random
from itertools import product

R=Random(369)
NIL=2**32-1

def mode(c):
    return min(c,key=lambda k:(-c[k],k))

def key(h):return h[1],h[0]

def suffixes(h):
    return tuple(dict.fromkeys(h[:n]+(NIL,)*(8-n) for n in (3,4,8)))

def fit(rows):
    global_count=Counter();one=defaultdict(Counter);two=defaultdict(Counter);long=defaultdict(Counter)
    for h,bank,y,g,n in rows:
        if g%5<2:continue
        global_count[y]+=n;one[h[0]][y]+=n;two[key(h)][y]+=n
        for s in suffixes(h):
            if s[2]!=NIL:long[s][y]+=n
    def read(h):
        for s in reversed(suffixes(h)):
            if s in long and sum(long[s].values())>=2:return mode(long[s])
        return mode(two[key(h)] or one[h[0]] or global_count)
    return read

def digit(r,f):
    b,j=f;x=r[1][b]
    return 3 if x==NIL else x//3**j%3

def leaves(rows,f):
    c=[Counter() for _ in range(3)]
    for r in rows:
        i=digit(r,f)
        if i<3:c[i][r[2]]+=r[4]
    return tuple(mode(x) if sum(x.values())>=2 else None for x in c)

def score(rows,f,l,base):
    gain=loss=diff=0
    for r in rows:
        a=base(r);i=digit(r,f);b=l[i] if i<3 else None
        if b is None or b==a:continue
        gain+=r[4]*(b==r[2]);loss+=r[4]*(a==r[2]);diff+=r[4]
    return gain,loss,diff

def proposal(fit_rows,disc,base,features):
    best=None;net=0
    for f in features:
        l=leaves(fit_rows,f);g,b,n=score(disc,f,l,base)
        if n>=8 and g-b>net:best=(f,l,g,b);net=g-b
    return best

def confirm(rows,f,l,base,other=None):
    out=[];gain=loss=proposed=accepted=0
    def pays(rs,i,y,read):
        groups=defaultdict(list)
        for r in rs:groups[r[3]].append(r)
        scores=[score(rr,f,tuple(y if j==i else None for j in range(3)),read) for rr in groups.values()]
        g,b,n=map(sum,zip(*scores)) if scores else (0,0,0)
        pos=sum(x>z for x,z,_ in scores);neg=sum(x<z for x,z,_ in scores)
        return n>=8 and g>b and pos>=2 and pos>neg,g,b
    for i,y in enumerate(l):
        if y is None:out.append(None);continue
        proposed+=1
        rs=[r for r in rows if digit(r,f)==i]
        ok,g,b=pays(rs,i,y,base)
        if other is not None:ok=ok and pays(rs,i,y,other)[0]
        out.append(y if ok else None)
        if ok:accepted+=1;gain+=g;loss+=b
    return tuple(out),(proposed,accepted,gain,loss)

FEATURES=list(product(range(3),range(4)))
def mass(rows):return sum(r[4] for r in rows)
def eligible(f,d,c):return mass(f)>=16 and mass(d)>=8 and mass(c)>=8 and len({r[3] for r in f})>=2

def decide(rows,read):
    f=[r for r in rows if r[3]%5>=2];d=[r for r in rows if r[3]%5==0];c=[r for r in rows if r[3]%5==1]
    if not eligible(f,d,c):return None
    base=lambda r:read(r[0]);p=proposal(f,d,base,FEATURES)
    audit=[mass(d),0,0,mass(c),0,0,0,0,0,0,0,0,0]
    if p is None:return (),(),tuple(audit)
    root,l,g,b=p;audit[1:3]=[g,b];audit[4]=1
    children=[]
    for i in range(3):
        fr,dr,cr=([r for r in q if digit(r,root)==i] for q in (f,d,c))
        if not eligible(fr,dr,cr):continue
        parent=lambda r:l[i] if l[i] is not None else base(r)
        q=proposal(fr,dr,parent,[z for z in FEATURES if z!=root])
        if q is None:continue
        z,ls,_,_=q
        ls=tuple(None if y==l[i] else y for y in ls)
        keep,a=confirm(cr,z,ls,base,parent)
        audit[9:13]=[x+y for x,y in zip(audit[9:13],a)]
        if any(v is not None for v in keep):children.append((i,z,keep))
    keep,a=confirm(c,root,l,base);audit[5:9]=a
    return (root,keep),tuple(children),tuple(audit)

def fixture(groups,pairs):
    rows=[]
    for p,x in pairs:
        for g in groups:
            for a,z in product(range(3),repeat=2):
                h=(x,p,50,51,52,53,54,55)
                bank=(3*a,3*z+1,2)
                y=(a*3+z+p)%81
                if R.randrange(9)==0:y=R.randrange(81)
                rows.append((h,bank,y,g,R.randrange(2,6)))
    return rows

def acquire(rows):
    by=defaultdict(list)
    for r in rows:by[key(r[0])].append(r)
    read=fit(rows)
    return by,read,{k:decide(v,read) for k,v in by.items()}

checks=reused=selected=recursive=refused=0
for _ in range(32):
    old=fixture(range(20),[(10,11),(20,21),(30,31),(40,41)])
    new=fixture(range(20,40),[(10,11),(60,61)])
    ob,oread,prior=acquire(old);nb,nread,exact=acquire(old+new)
    affected={key(r[0]) for r in new}
    got={}
    for k,rs in nb.items():
        if k in affected:got[k]=decide(rs,nread)
        else:
            assert ob[k]==rs and all(oread(r[0])==nread(r[0]) for r in rs)
            got[k]=prior[k];reused+=1
            selected+=bool(prior[k][0]);recursive+=bool(prior[k][1]);refused+=prior[k][2][5]-prior[k][2][6]
    assert got==exact
    assert tuple(map(sum,zip(*(x[2] for x in got.values()))))==tuple(map(sum,zip(*(x[2] for x in exact.values()))))
    checks+=len(exact)
print(dict(fibres=checks,unchanged=reused,unchanged_root_proposals=selected,unchanged_recursive=recursive,refused_root_leaves=refused))
