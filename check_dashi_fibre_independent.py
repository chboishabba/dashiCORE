import numpy as np
rng=np.random.default_rng(369)
addr=0;coeff=0;fine=0
for d in [0,1,2,4,7,10]:
 B=3**d;P=3**np.arange(d,dtype=np.int64);D=(np.arange(B)[:,None]//P)%3
 families=[np.zeros((1,d),dtype=np.int64), np.eye(d,dtype=np.int64)[:min(2,d)], rng.integers(0,3,(min(3,d),d)),np.eye(d,dtype=np.int64) if d<=4 else rng.integers(0,3,(5,d))]
 X=rng.integers(-1,2,(B,9),dtype=np.int64);J=(np.arange(9)[:,None]//np.array([1,3]))%3
 for H in families:
  if not len(H):continue
  U=H.copy();piv=[];r=0
  for j in range(d):
   k=np.flatnonzero(U[r:,j])
   if not len(k):continue
   k=int(k[0])+r;U[[k,r]]=U[[r,k]];U[r]=U[r]*U[r,j]%3
   for i in range(len(U)):
    if i!=r:U[i]=(U[i]-U[i,j]*U[r])%3
   piv.append(j);r+=1
  U=U[:r];free=[i for i in range(d) if i not in piv];Q=3**r;S=3**len(free)
  Y=(np.arange(Q)[:,None]//(3**np.arange(r,dtype=np.int64)))%3;Z=(np.arange(S)[:,None]//(3**np.arange(len(free),dtype=np.int64)))%3
  coords=np.zeros((Q,S,d),dtype=np.int64);coords[:,:,free]=Z[None,:,:];coords[:,:,piv]=(Y[:,None,:]-Z[None,:,:]@U[:,free].T)%3
  b=coords@P;assert np.array_equal(np.sort(b.ravel()),np.arange(B));assert np.array_equal(coords@U.T%3,np.broadcast_to(Y[:,None,:],(Q,S,r)));addr+=B
  C=H[:,piv];assert np.array_equal(C@U%3,H)
  for chunk in [64,256,4096]:
   A=np.zeros((Q,9),dtype=np.int64)
   for z in range(0,S,chunk):A+=X[b[:,z:z+chunk]].sum(axis=1)
   # retain relative coordinates except representative; sum reopens it
   assert np.array_equal(A-X[b[:,1:]].sum(axis=1),X[b[:,0]]);fine+=Q*9
   for f in [0,1,4,8]:
    mask=(J@J[f])%3;vals=np.stack([A[:,mask==i].sum(axis=1) for i in range(3)],axis=1)
    local=np.stack([vals[:,0]-vals[:,2],vals[:,1]-vals[:,2]],axis=1)
    for h,c in zip(H,C):
     q=Y@c%3;u,v=local.T
     z=np.stack([np.where(q==0,u,np.where(q==1,-v,v-u)),np.where(q==0,v,np.where(q==1,u-v,-u))],axis=1).sum(axis=0)
     direct=(D@h%3)[:,None]+mask[None,:];counts=[X[direct%3==i].sum() for i in range(3)]
     assert np.array_equal(z,[counts[0]-counts[2],counts[1]-counts[2]]);coeff+=2
print(dict(address_reopenings=addr,scalar_comparisons=coeff,relative_fine_reopenings=fine))
