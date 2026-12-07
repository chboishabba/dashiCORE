"""Independent no-oracle-cardinality test of soft pitch-support chord ranking."""
import numpy as np

SHAPES = (('maj',(0,4,7)),('min',(0,3,7)),('dim',(0,3,6)),('aug',(0,4,8)),('sus2',(0,2,7)),('sus4',(0,5,7)),('7',(0,4,7,10)),('maj7',(0,4,7,11)),('m7',(0,3,7,10)),('mMaj7',(0,3,7,11)),('m7b5',(0,3,6,10)),('dim7',(0,3,6,9)),('6',(0,4,7,9)),('m6',(0,3,7,9)),('9',(0,2,4,7,10)),('maj9',(0,2,4,7,11)),('m9',(0,2,3,7,10)))
TEMPLATES=np.array([[int((p-r)%12 in s) for p in range(12)] for r in range(12) for _,s in SHAPES])

def rank(chroma,frac=.3):
    peak=max(chroma)
    if peak<=0:return []
    support=np.minimum(1.,chroma/(peak*frac))
    cost=np.abs(TEMPLATES-support).sum(axis=1)
    best=min(cost)
    return np.flatnonzero(cost<=best+1e-9)

def main():
    rng=np.random.default_rng(369);n=16384;rate=48000;t=np.arange(n)/rate;win=np.hanning(n)
    notes=np.arange(40,85);frequencies=440*2**((notes-69)/12);hs=np.arange(1,7)
    phases=2*np.pi*t[:,None]*frequencies[None,:]
    basis=np.cos(phases[:,:,None]*hs[None,None,:])
    dictionary=np.abs(np.fft.rfft((basis@ (hs**-1.2))*win[:,None],axis=0))
    dictionary/=np.linalg.norm(dictionary,axis=0)
    gram=dictionary.T@dictionary
    strong=hs**-.45;strong[0]*=.18
    d2=np.abs(np.fft.rfft((basis@strong)*win[:,None],axis=0));d2/=np.linalg.norm(d2,axis=0)
    bank=[(dictionary,gram),(d2,d2.T@d2)]
    tested=('maj','min','7','m7','m7b5','dim7','maj7','m6')
    results=[]
    for name,decay,noise,fund in [('matched',1.2,.02,1.),('strong-overtones',.45,.02,.18)]:
        exact=0;included=0;ambiguous=0;total=0;selected_exact=0;selected_included=0;selected_families=[0,0]
        for root in range(48,60):
            for quality,shape in SHAPES:
                if quality not in tested:continue
                ps=[root+d for d in shape];truth=np.array([int(p in {v%12 for v in ps}) for p in range(12)])
                x=np.zeros(n)
                for p in ps:
                    amps=hs**-decay;amps[0]*=fund
                    x+=rng.uniform(.5,1.5)*(np.cos(2*np.pi*t[:,None]*440*2**((p-69)/12)*hs+rng.uniform(0,2*np.pi,6))@amps)
                x+=rng.normal(0,noise,n);y=np.abs(np.fft.rfft(x*win));z=dictionary.T@y;fit=np.zeros(len(notes))
                for _ in range(32):
                    for j in range(len(notes)):fit[j]=max(0.,fit[j]+(z[j]-gram[j]@fit)/gram[j,j])
                chroma=np.bincount(notes%12,weights=fit,minlength=12);w=rank(chroma)
                fits=[(np.linalg.norm(y-dictionary@fit),0,fit)]
                for idx,(D,G) in enumerate(bank[1:],1):
                    zz=D.T@y;xx=np.zeros(len(notes))
                    for _ in range(32):
                        for j in range(len(notes)):xx[j]=max(0.,xx[j]+(zz[j]-G[j]@xx)/G[j,j])
                    fits.append((np.linalg.norm(y-D@xx),idx,xx))
                _,fi,fx=min(fits,key=lambda v:v[0]);selected_families[fi]+=1
                bw=rank(np.bincount(notes%12,weights=fx,minlength=12));bg=[np.array_equal(TEMPLATES[i],truth) for i in bw]
                selected_exact+=bool(len(bg) and all(bg));selected_included+=bool(any(bg))
                good=[np.array_equal(TEMPLATES[i],truth) for i in w]
                exact+=bool(len(good) and all(good));included+=bool(any(good));ambiguous+=len(w)>1;total+=1
        results.append((name,total,exact,included,ambiguous,selected_exact,selected_included,selected_families))
    for r in range(12):
        for _,s in SHAPES:
            truth=np.array([int((p-r)%12 in s) for p in range(12)],float)
            assert all(np.array_equal(TEMPLATES[i],truth) for i in rank(truth))
    assert len(rank(np.zeros(12)))==0
    print('204 exact template controls, silence refusal; no-oracle acoustic results:',results)
if __name__=='__main__':main()
