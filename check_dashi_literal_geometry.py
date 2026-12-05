"""Execute selected literal GLSL functions with explicit uint32 semantics.

No GPU fallback. Workgroup main/barrier/driver semantics are NOT modeled here.
The production GLSL is extracted, not rewritten as an independent oracle.
"""
from pathlib import Path
import re
import subprocess
import tempfile

CPP=r'''
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
using uint=uint32_t;
using W=std::vector<uint>;
static void need(bool b){if(!b)throw std::runtime_error("literal geometry");}
struct uvec2{uint x,y;uvec2(uint a,uint b):x(a),y(b){}};
struct ivec2{int x,y;ivec2(int a,int b):x(a),y(b){}};
static uvec2 operator|(uvec2 a,uvec2 b){return {a.x|b.x,a.y|b.y};}
static uvec2 operator<<(uvec2 a,uint b){return {a.x<<b,a.y<<b};}
static int bitCount(uint a){return __builtin_popcount(a);}
static uint uaddCarry(uint a,uint b,uint& c){uint64_t v=uint64_t(a)+b;c=v>>32;return uint(v);}
static void umulExtended(uint a,uint b,uint& h,uint& l){uint64_t v=uint64_t(a)*b;h=v>>32;l=uint(v);}
#include "literal.hpp"
static uint pow3(uint d){uint v=1;while(d--)v*=3;return v;}
static uint phase(uint a,uint b){uint v=0;while(b){v+=(a%3)*(b%3);a/=3;b/=3;}return v%3;}
static uint mul(uint a,uint b,uint p){return uint(uint64_t(a)*b%p);}
static uint power(uint a,uint n,uint p){uint v=1;for(;n;n>>=1,a=mul(a,a,p))if(n&1)v=mul(v,a,p);return v;}
static uint ni(uint p){uint x=1;for(int i=0;i<5;++i)x*=2-p*x;need(p*x==1);return 0-x;}
static uint mod(int a,uint p){return uint((a%int(p)+int(p))%int(p));}
static W lut(){W out;for(uint i=0;i<243;++i){uint s=0,p=0,t=i;for(uint j=0;j<5;++j,t/=3){if(t%3!=1)s|=1u<<j;if(t%3==2)p|=1u<<j;}out.push_back(s|(p<<5));}return out;}
static uvec2 masks(uint a){uint s=0,p=0;for(uint i=0;a;++i,a/=3){if(a%3)s|=1u<<i;if(a%3==1)p|=1u<<i;}return {s,p};}
static uint smith(uint x,uint y){uint rank=0,w=1;for(uint i=0;i<9;++i){uint t=y%3;rank+=t*w;w*=3;uint yy=mod(int(x)-int(t),81);x=mod(int(yy)-int(y/3),81);y=yy;}return rank;}
static std::pair<uint,uint> chart(uint rank){int x=0,y=0;for(int i=8;i>=0;--i){int t=rank/pow3(i)%3,z=t+y;y=t+3*(y-x);x=z;}return {mod(x,81),mod(y,243)};}
int main(){
 namespace E=extension_project;namespace C=extension_consume;namespace F=fibre_project;namespace T=packed_tensor_first;
 F::lut=T::lut=lut();std::mt19937 rng(369);
 uint64_t rankChecks=0,phaseChecks=0,addressChecks=0,wordChecks=0;
 for(uint a=0;a<19683;++a){
  auto v=T::decode9(a);
  for(uint k=0;k<9;++k){uint m0=0,m1=0;int c[3]={};uint t=a;
   for(uint j=0;j<9;++j,t/=3){uint r=phase(j,k);if(r==0)m0|=1u<<j;if(r==1)m1|=1u<<j;c[r]+=int(t%3)-1;}
   auto x=T::localPair(v,m0,m1);need(x.x==c[0]-c[2]&&x.y==c[1]-c[2]);rankChecks+=2;
  }
 }
 for(uint a=0;a<59049;++a){auto x=F::digits10(a),m=masks(a);need(x.x==m.x&&x.y==m.y);phaseChecks+=2;
  for(uint k:{0u,1u,2u,59048u,uint(rng()%59049)}){need(F::dot3(x,masks(k))==int(phase(a,k)));++phaseChecks;}
 }
 for(uint a=1;a<=81;a*=3)for(uint c=1;c<=243;c*=3)for(uint b=0;b<a;++b){
  if(b*(243/c)%a)continue;
  uint Q=a*c,S=19683/Q;
  E::meta={483729409,256,0,S,a,b,c};E::p.Q=Q;
  W cover(19683,0);
  for(uint y=0;y<Q;++y)for(uint z=0;z<S;++z){
   uint x=E::addressOf(y,z);need(x<19683);++cover[x];
   auto xy=chart(x);uint q=xy.second/c;need(xy.second%c*a+mod(int(xy.first)-int(q*b),a)==y);
   ++addressChecks;
  }
  need(std::all_of(cover.begin(),cover.end(),[](uint v){return v==1;}));
 }
 for(uint n:{1u,9u,81u,65536u,1048576u})for(uint Q=1;Q<=n;++Q)if(n%Q==0){
  E::meta={483729409,256,1,n/Q};E::p.Q=Q;
  for(uint i=0;i<257;++i){uint y=rng()%Q,z=rng()%(n/Q),a=E::addressOf(y,z);need(a<n&&a%Q==y&&a/Q==z);++addressChecks;}
 }
 // Test all six admitted lanes, including values near 2^31.
 for(uint p:{998244353u,1004535809u,1811939329u,2013265921u,483729409u,1088391169u}){
  C::meta={p,ni(p),1,1,1};uint ri=power(uint((uint64_t(1)<<32)%p),p-2,p);
  for(uint j=0;j<8192;++j){uint a=j%3==0?p-1:rng()%p,b=j%5==0?p-1:rng()%p;
   need(C::addmod(a,b)==(uint64_t(a)+b)%p);
   need(C::mont(a,b)==mul(mul(a,b,p),ri,p));wordChecks+=2;
  }
 }
 for(uint m:{1u,3u,243u,65535u,65536u,1048576u}){C::meta={483729409,0,m,1,1,0};
  for(uint j=0;j<8192;++j){uint a=rng()%m,b=rng()%m;C::meta[5]=a;need(C::exponent(0,b)==uint64_t(a)*b%m);++phaseChecks;}
 }
 // Exhaust all Smith character/representative phase numerators for selected
 // admitted orders; the quotient exponent must be an exact division.
 for(uint o:{1u,3u,9u,27u,81u,243u})for(uint a:{1u,3u,9u,27u,81u}){
  C::meta={483729409,0,o,0,a,0,0};
  for(uint j=0;j<8192;++j){uint u=rng()%81,v=rng()%243,y=rng()%(a*243);uint scale=243/o;
   u=u/scale*scale;v=v/scale*scale;C::meta[5]=u;C::meta[6]=v;
   uint e=(3*u*(y%a)+v*(y/a))%243;need(e%scale==0&&C::exponent(0,y)==e/scale);++phaseChecks;
  }
 }
 // Construct actual canonical tensor charts with arbitrary free coefficients.
 for(uint d=0;d<=10;++d)for(uint r=0;r<=d;++r){
  uint Q=pow3(r),S=pow3(d-r);F::meta={r,d-r,0,1,256};W rows;
  for(uint j=r;j<d;++j)F::meta.push_back(pow3(j));
  for(uint j=0;j<r;++j){uint a=rng()%S;rows.push_back(a);auto x=masks(a);F::meta.insert(F::meta.end(),{pow3(j),x.x,x.y});}
  W cover(Q*S,0);
  for(uint y=0;y<Q;++y)for(uint z=0;z<S;++z){uint a=F::address(y,z);need(a<Q*S&&a/Q==z);++cover[a];
   for(uint j=0;j<r;++j)need((a/pow3(j)%3+phase(z,rows[j]))%3==y/pow3(j)%3);
   ++addressChecks;
  }
  need(std::all_of(cover.begin(),cover.end(),[](uint v){return v==1;}));
 }
 std::cout<<"LITERAL_GEOMETRY_PASS rank_coordinates="<<rankChecks<<" phase_coordinates="<<phaseChecks<<" addresses="<<addressChecks<<" word_checks="<<wordChecks<<"\n";
}
'''

def functions(text,names):
    out=[]
    for name in names:
        m=re.search(r'\b(?:uint|int|uvec2|ivec2)\s+'+name+r'\([^{}]*\)\s*\{',text)
        if not m:raise ValueError("missing literal function "+name)
        depth=1;i=m.end()
        while depth:
            if text[i]=='{':depth+=1
            if text[i]=='}':depth-=1
            i+=1
        out.append(text[m.start():i])
    return '\n'.join(out)

def translate(root,name,decl,names):
    text=(root/('dashi_fft_'+name+'.comp')).read_text()
    text=re.sub(r'//[^\n]*','',text)
    return 'namespace '+name+' {\n'+decl+'\n'+functions(text,names)+'\n}\n'

def main():
    root=Path(__file__).resolve().parent/'gpu_shaders'
    sources=[
      ('extension_project','W meta;struct{uint Q;} p;',('inverseSmith','addressOf')),
      ('extension_consume','W meta;',('addmod','mont','exponent')),
      ('fibre_project','W meta,lut;',('digits5','digits10','dot3','address')),
      ('packed_tensor_first','W lut;',('decode9','signedSum','localPair')),
    ]
    with tempfile.TemporaryDirectory(prefix='dashi-geometry-') as tmp:
        p=Path(tmp);(p/'literal.hpp').write_text(''.join(translate(root,*s) for s in sources))
        (p/'check.cpp').write_text(CPP)
        subprocess.run(['g++','-O2','-std=c++17','-Wall','-Wextra','-Werror','-Wno-unused-variable',str(p/'check.cpp'),'-o',str(p/'check')],check=True,timeout=90)
        subprocess.run([str(p/'check')],check=True,timeout=90)

if __name__=='__main__':main()
