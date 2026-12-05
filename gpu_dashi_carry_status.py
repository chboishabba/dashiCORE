"""Paper9 ordered carry transition with an independent CRT refusal bit.

The original low word and three transition outputs are unchanged. A flag
in the high bit of f(0) carries the OR of source refusal flags. It is never
used as an index or an incoming carry. CPU oracle only.
"""
MASK=(1<<32)-1
BAD=1<<31
IDENTITY=(0,0,1,2)

def init(records,i):
    n=len(records)
    x=(records[i][0] if i<n else 0)+(records[i-1][1] if 1<=i<=n else 0)+(records[i-2][2] if 2<=i<=n+1 else 0)
    low=x&MASK;q=x>>32
    f=[(x+c)>>32 for c in range(3)]
    if any(not 0<=v<=2 for v in f):raise ValueError("carry outside original domain")
    bad=BAD if i<n and records[i][3] else 0
    return low,f[0]|bad,f[1],f[2]

def compose(f,g):
    bad=(f[1]|g[1])&BAD
    return (f[0],(f[1+(g[1]&3)]&3)|bad,f[1+g[2]]&3,f[1+g[3]]&3)

def scan(a):
    a=list(a);s=1
    while s<len(a):
        a=[f if i<s else compose(f,a[i-s]) for i,f in enumerate(a)];s*=2
    return a

def normalize(records,*,hierarchical=True):
    if not records:raise ValueError("nonempty grouped coefficients")
    a=[init(records,i) for i in range(len(records)+2)]
    if not hierarchical:
        b=scan(a)
        return [((f[0]+(b[i-1][1]&3 if i else 0))&MASK) for i,f in enumerate(b)]+[b[-1][1]]
    local=[];summary=[]
    for i in range(0,len(a),256):
        block=scan(a[i:i+256]);local+=block;summary.append(block[-1])
    blockprefix=scan(summary);out=[]
    for i,f in enumerate(local):
        block=i//256
        c=0 if not block else blockprefix[block-1][1]&3
        if i%256:c=local[i-1][1+c]&3
        out.append((f[0]+c)&MASK)
    return out+[blockprefix[-1][1]]
