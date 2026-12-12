"""Independent exact arithmetic controls, not compiled or physical evidence."""
import itertools,random
R=1<<32
FIELDS=(998244353,1004535809,1811939329,2013265921,483729409,1088391169)
def root(p,n):
    assert (p-1)%n==0
    for a in range(2,10000):
        w=pow(a,(p-1)//n,p)
        if pow(w,n,p)==1 and all(pow(w,j,p)!=1 for j in range(1,n)):return w
    raise AssertionError("root")
def chart(r):
    x=y=0
    for j in reversed(range(9)):
        t=r//3**j%3;x,y=t+y,t+3*(y-x)
    return x%81,y%243
def rev(i,rs):
    k=0
    for r in rs:k=k*r+i%r;i//=r
    return k
def direct(xs,w,p):
    return [sum(x*pow(w,j*k,p) for j,x in enumerate(xs))%p for k in range(len(xs))]
def stages(xs,w,p,rs):
    n=len(xs);v=[xs[rev(i,rs)]%p for i in range(n)];span=1
    for r in rs:
        span*=r;m=span//r
        v=[sum(v[(i//span)*span+j*m+i%m]*pow(w,j*(i%span)*(n//span),p) for j in range(r))%p for i in range(n)]
    return v
def main():
    rng=random.Random(369)
    inv={chart(r):r for r in range(19683)};assert len(inv)==19683
    p=483729409;w=root(p,243);a,b,c=3,1,81;Q,S=243,81
    def addr(y,z):return inv[(y%a+z%27*a+z//27*b)%81,y//a+z//27*c]
    assert len({addr(y,z) for y in range(Q) for z in range(S)})==19683
    raw=[rng.randrange(p) for _ in range(19683)]
    coarse=[sum(raw[addr(y,z)] for z in range(S))%p for y in range(Q)]
    for u,v in ((0,0),(0,3),(27,2)):
        assert (3*u*a)%243==0 and (3*u*b+v*c)%243==0
        assert sum(x*pow(w,(3*u*chart(i)[0]+v*chart(i)[1])%243,p) for i,x in enumerate(raw))%p==sum(x*pow(w,(3*u*(y%a)+v*(y//a))%243,p) for y,x in enumerate(coarse))%p
    cases=mont=0
    for p in FIELDS:
        for n,rs in ((8,(2,2,2)),(8,(4,2))):
            w=root(p,n)
            for _ in range(20):
                a=[rng.randrange(-200,201) for _ in range(n)];b=[rng.randrange(-200,201) for _ in range(n)]
                fa,fb=stages(a,w,p,rs),stages(b,w,p,rs)
                assert fa==direct(a,w,p) and fb==direct(b,w,p)
                got=[x*pow(n,-1,p)%p for x in stages([x*y%p for x,y in zip(fa,fb)],pow(w,-1,p),p,rs)]
                assert got==[sum(a[j]*b[(k-j)%n] for j in range(n))%p for k in range(n)];cases+=1
        ni=-pow(p,-1,R)%R
        for x,y in itertools.product([0,1,p-1,p//2]+[rng.randrange(p) for _ in range(30)],repeat=2):
            t=x*y;q=(t%R)*ni%R;v=(t+q*p)//R
            assert (t+q*p)%R==0 and 0<=v<2*p<R and (v-p if v>=p else v)==x*y*pow(R,-1,p)%p;mont+=1
    checks=0
    for n in (1,63,255,257):
        for bad in (False,True):
            coeff=[[rng.randrange(R) for _ in range(3)] for _ in range(n)];N=n+2
            col=[sum(coeff[i-j][j] for j in range(3) if 0<=i-j<n) for i in range(N)]
            local=[[x%R,(x//R)|((1<<31) if bad and i==n//2 else 0),(x+1)//R,(x+2)//R] for i,x in enumerate(col)]
            def compose(f,g):return [f[0],(f[1+(g[1]&3)]&3)|((f[1]|g[1])&(1<<31)),f[1+g[2]]&3,f[1+g[3]]&3]
            def prefix(lo,hi):
                out=[];flag=0;cs=[0,1,2]
                for i in range(lo,hi):
                    flag|=local[i][1]&(1<<31);cs=[(col[i]+c)//R for c in cs];out.append([col[i]%R,cs[0]|flag,cs[1],cs[2]])
                return out
            def scan(v):
                s=1
                while s<len(v):v=[f if i<s else compose(f,v[i-s]) for i,f in enumerate(v)];s*=2
                return v
            ref=prefix(0,N);assert scan(local)==ref
            blocks=[scan(local[i:i+256]) for i in range(0,N,256)];sp=scan([b[-1] for b in blocks])
            assert sp==[ref[min((i+1)*256,N)-1] for i in range(len(blocks))]
            got=[]
            for i in range(N):
                b,j=divmod(i,256);c=0 if b==0 else sp[b-1][1]&3
                if j:c=blocks[b][j-1][1+c]&3
                got.append((blocks[b][j][0]+c)%R)
            carry=0;want=[]
            for x in col:want.append((x+carry)%R);carry=(x+carry)//R
            assert got==want and sp[-1][1]==carry|((1<<31) if bad else 0);checks+=N
    print(dict(smith_ranks=19683,ramified_characters=3,ntt_convolutions=cases,montgomery_checks=mont,carry_columns=checks))
if __name__=="__main__":main()
