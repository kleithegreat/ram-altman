// replay an MCT1 trace: GPU cache per group, then a host pool behind it
#include <cstdio>
#include <cstdint>
#include <vector>
#include <map>
#include <set>
#include <cmath>
#include <algorithm>
#include <string>
#include <cstdlib>
#include <cstring>
using namespace std;
struct Rec{int il,n_used;vector<int>ids;};
struct Group{vector<int>layers;uint64_t bytes;};
vector<Group>G;vector<Rec>R;int nl,nu,NE=512;
void load(const char*p){FILE*f=fopen(p,"rb");char m[4];fread(m,1,4,f);auto u32=[&]{uint32_t v;fread(&v,4,1,f);return v;};auto u64=[&]{uint64_t v;fread(&v,8,1,f);return v;};
 nl=u32();nu=u32();int ng=u32();for(int i=0;i<ng;i++){Group g;u32();u32();int n=u32();while(n--)g.layers.push_back(u32());u64();u64();u64();u64();u64();int nt=u32();g.bytes=0;while(nt--)g.bytes+=u64();G.push_back(g);}
 int h[3];while(fread(h,4,3,f)==3){Rec r{h[0],h[1],vector<int>(h[2])};fread(r.ids.data(),4,h[2],f);R.push_back(r);}}
// score cache: evict the lowest score; kinds: up=CRF class policy, lru, lfu(half), bel
struct Cache{int cap;string kind;double half;vector<char>in;vector<double>crf;vector<int64_t>last;vector<int64_t>nxt;int64_t t=0;vector<int>items;vector<int>pos;
 Cache(int cap,string k,double h):cap(cap),kind(k),half(h),in(nl*NE),crf(nl*NE),last(nl*NE,-1),nxt(nl*NE,INT64_MAX),pos(nl*NE,-1){}
 void use(int k){crf[k]=crf[k]*exp2(-(double)(t-last[k])/half)+1;if(last[k]<0)crf[k]=1;last[k]=t;}
 double score(int k){if(kind=="lru")return last[k];if(kind=="lfu")return crf[k]*exp2(-(double)(t-last[k])/half);if(kind=="bel")return -(double)nxt[k];
  double c=min(7.0,floor(log2(max(1.0,crf[k]))));return -(double)(t-last[k])*exp2(-c)+1e-9*last[k];}
 int evict(const set<int>&prot){int b=-1;double bs=1e300;for(int k:items){if(prot.count(k))continue;double s=score(k);if(s<bs){bs=s;b=k;}}return b;}
 void add(int k){pos[k]=items.size();items.push_back(k);in[k]=1;}
 void rem(int k){int p=pos[k];items[p]=items.back();pos[items[p]]=p;items.pop_back();in[k]=0;}
};
int main(int c,char**v){load(v[1]);double gmib=atof(v[2]);string gk=v[3];double gh=atof(v[4]);double hgib=atof(v[5]);string hk=v[6];double hh=atof(v[7]);int excl=atoi(v[8]);double dupmin=c>9?atof(v[9]):0;int64_t wb=0;
 vector<int>gof(nl,-1);double tot=0;for(auto&g:G)tot+=g.bytes*g.layers.size()*512.0;vector<Cache>C;vector<Cache>H;
 for(size_t i=0;i<G.size();i++){double hb=G[i].bytes*G[i].layers.size()*512.0;C.emplace_back((int)(gmib*1048576*hb/tot/G[i].bytes),gk,gh);H.emplace_back((int)(min(1.0,hgib*1073741824/tot)*G[i].layers.size()*512),hk,hh);for(int l:G[i].layers)gof[l]=i;}
 // next use
 vector<vector<int64_t>>nx(R.size());{vector<int64_t>n(nl*NE,INT64_MAX);for(int64_t i=R.size()-1;i>=0;i--){for(int e:R[i].ids){nx[i].push_back(n[R[i].il*NE+e]);}for(int e:R[i].ids)n[R[i].il*NE+e]=i;}}
 // warm host: coldest never-seen start resident in arbitrary order (fill whole layers evenly)
 for(size_t i=0;i<G.size();i++){int n=0;for(int e=0;e<NE&&n<H[i].cap;e++)for(int l:G[i].layers)if(n<H[i].cap){H[i].add(l*NE+e);n++;}}
 int64_t acc=0,gm=0,hm=0,tok=0,hm2=0;double up=0,rd=0;vector<int64_t>clk(nl);
 for(size_t i=0;i<R.size();i++){auto&r=R[i];int g=gof[r.il];Cache&c=C[g];Cache&h=H[g];int nt=r.ids.size()/r.n_used;set<int>prot;for(int e:r.ids)prot.insert(r.il*NE+e);clk[r.il]+=nt;c.t=h.t=clk[r.il];bool small=nt<=8;if(r.il==3)tok+=nt;
  for(size_t j=0;j<r.ids.size();j++){int k=r.il*NE+r.ids[j];c.nxt[k]=h.nxt[k]=nx[i][j];}
  for(int k:prot){c.use(k);h.use(k);}
  for(int k:prot){acc++;if(c.in[k])continue;gm++;up+=G[g].bytes;
   if(!h.in[k]){hm++;if(i>R.size()/2)hm2++;rd+=G[g].bytes;}
   int vk=-1;if((int)c.items.size()>=c.cap){vk=c.evict(prot);c.rem(vk);}c.add(k);
   if(excl==1){ if(h.in[k])h.rem(k); if(vk>=0&&!h.in[vk]){ if((int)h.items.size()>=h.cap){int w=h.evict(prot);h.rem(w);} h.add(vk);} }
   else if(excl>=2){
     auto room=[&](){ if((int)h.items.size()<h.cap)return; int w=-1;double b=-1;for(int q:h.items){if(prot.count(q)||!c.in[q])continue;double sc=c.crf[q]*exp2(-(double)(c.t-c.last[q])/128);if(sc>b){b=sc;w=q;}} if(w<0||b<dupmin)w=h.evict(prot); h.rem(w);};
     if(!h.in[k]){room();h.add(k);}
     if(excl==2&&vk>=0&&!h.in[vk]){wb++;room();h.add(vk);} }
   else if(!h.in[k]){ if((int)h.items.size()>=h.cap){int w=h.evict(prot);h.rem(w);}h.add(k);} }
 }
 printf("gpu %.0fMiB %s/%g host %.1fGiB %s/%g excl%d: hit %.2f%% up %.1f MiB/tok, disk reads/tok %.3f (2nd half %.3f) %.2f MiB/tok, tok %ld wb/tok %.2f dupmin %g\n",gmib,gk.c_str(),gh,hgib,hk.c_str(),hh,excl,100.0*(acc-gm)/acc,up/1048576/tok,(double)hm/tok,2.0*hm2/tok,rd/1048576/tok,tok,(double)wb/tok,dupmin);
}
