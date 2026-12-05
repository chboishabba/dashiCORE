"""Original Eisenstein Smith digit chart at arbitrary finite depth.

The signed integer step is a bijection of Z^2 with digit x tail.
Finite periods alternate: M=3^(depth//2), N=3^((depth+1)//2).
No tensor-group interpretation.
"""
def periods(depth):
    if not isinstance(depth,int) or depth<0:raise ValueError("ramified depth")
    return 3**(depth//2),3**((depth+1)//2)

def split(x,y):
    q,t=divmod(y,3)
    return t,x-t-q,x-t

def reopen(t,x,y):
    if not 0<=t<3:raise ValueError("ramified digit")
    return t+y,t+3*(y-x)

def signed_decode(x,y,depth):
    periods(depth)
    rank=0;w=1
    for _ in range(depth):
        t,x,y=split(x,y);rank+=t*w;w*=3
    return rank,(x,y)

def signed_encode(rank,depth,tail=(0,0)):
    M,N=periods(depth)
    if not 0<=rank<M*N:raise ValueError("ramified rank")
    x,y=tail
    for j in range(depth-1,-1,-1):
        x,y=reopen(rank//3**j%3,x,y)
    return x,y

def smith_chart(rank,depth=9):
    M,N=periods(depth);x,y=signed_encode(rank,depth)
    return x%M,y%N

def inverse_smith(x,y,depth=9):
    M,N=periods(depth)
    if not 0<=x<M or not 0<=y<N:raise ValueError("Smith address")
    # Reduce at the actual next depth, not a tensor digitwise quotient.
    rank=0;w=1
    for d in range(depth,0,-1):
        t,x,y=split(x,y);rank+=t*w;w*=3
        M,N=periods(d-1);x%=M;y%=N
    return rank

def shader_inverse9(x,y):
    """Literal old fixed-depth GLSL lift, independent control."""
    if not 0<=x<81 or not 0<=y<243:raise ValueError("Smith address")
    rank=0;w=1
    for _ in range(9):
        t=y%3;rank+=t*w;w*=3
        yy=(x-t)%81;x=(yy-(y-t)//3)%81;y=yy
    return rank
