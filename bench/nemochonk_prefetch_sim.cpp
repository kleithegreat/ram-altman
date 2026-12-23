// replay a trace with guesses: demand misses, wasted prefetches and a link/compute timing model (us)
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <map>
using namespace std;struct Rec{int il,nu;vector<int>ids;};struct Group{vector<int>layers;uint64_t bytes;};vector<Group>G;vector<Rec>R;int nl,nu,NE=512;
void load(const char*p){FILE*f=fopen(p,"rb");char m[4];fread(m,1,4,f);auto u32=[&]{uint32_t v;fread(&v,4,1,f);return v;};auto u64=[&]{uint64_t v;fread(&v,8,1,f);return v;};nl=u32();nu=u32();int ng=u32();for(int i=0;i<ng;i++){Group g;u32();u32();int n=u32();while(n--)g.layers.push_back(u32());u64();u64();u64();u64();u64();int nt=u32();g.bytes=0;while(nt--)g.bytes+=u64();G.push_back(g);}int h[3];while(fread(h,4,3,f)==3){Rec r{h[0],h[1],vector<int>(h[2])};fread(r.ids.data(),4,h[2],f);R.push_back(r);}}
int main(int c,char**v){load(v[1]);double gmib=atof(v[2]);int ranks=atoi(v[3]);int maxp=atoi(v[4]);double A=atof(v[5]),M=atof(v[6]);double rate=24200;/*bytes per us*/
 int N=nl*NE;vector<int>gof(nl);double tot=0;for(auto&g:G)tot+=g.bytes*g.layers.size()*512.;vector<vector<int>>items(G.size());vector<int>cap;for(size_t i=0;i<G.size();i++){cap.push_back(gmib*1048576*G[i].layers.size()*512/tot);for(int l:G[i].layers)gof[l]=i;}
 vector<char>in(N),spec(N);vector<double>crf(N),arr(N);vector<int64_t>last(N,-1),clk(nl),hold(N,-1);int64_t gen=0;
 auto victim=[&](int g){int b=-1;double bs=-1;for(int i=0;i<(int)items[g].size();i++){int k=items[g][i];if(hold[k]==gen)continue;double cl=min(7.,floor(log2(max(1.,crf[k]))));double s=(clk[k/NE]-last[k])*exp2(-cl);if(s>bs){bs=s;b=i;}}return b;};
 auto insert=[&](int k){int g=gof[k/NE];if((int)items[g].size()>=cap[g]){int i=victim(g);in[items[g][i]]=0;spec[items[g][i]]=0;items[g][i]=k;}else items[g].push_back(k);in[k]=1;};
 double t=0,link=0;int64_t dem=0,pre=0,used=0,tok=0;double db=0,pb=0;double cpu=22;
 vector<vector<int>>gs(nl);int prevl=-1;double stall=0;
 for(size_t i=0;i<R.size();i++){auto&r=R[i];if(r.il&0x10000)continue;if(r.nu!=nu||r.ids.size()!=(size_t)nu)continue;int l=r.il,g=gof[l];if(l<=prevl){tok++;t+=1500;}
  // extra attention-only layers
  if(prevl>=0&&l>prevl+1)t+=A*.6*(l-prevl-1);prevl=l;gen++;clk[l]++;
  vector<int>gg;int nx=-1;if(i+1<R.size()&&(R[i+1].il&0x10000)){nx=R[i+1].il&0xffff;for(int j=0;j<min<int>(ranks,R[i+1].ids.size());j++)gg.push_back(nx*NE+R[i+1].ids[j]);}
  double now=t+cpu; double ready=0;vector<int>ms;for(int e:r.ids){int k=l*NE+e;hold[k]=gen;crf[k]=last[k]<0?1:crf[k]*exp2(-(clk[l]-last[k])/128.)+1;last[k]=clk[l];if(in[k]){if(spec[k]){used++;spec[k]=0;ready=max(ready,arr[k]);}}else ms.push_back(k);}
  for(int k:ms){insert(k);dem++;db+=G[g].bytes;link=max(link,now)+G[g].bytes/rate;ready=max(ready,link);}
  for(int k:gg)if(in[k])hold[k]=gen;int np=0;for(int k:gg){if(in[k]||np>=maxp)continue;insert(k);hold[k]=gen;spec[k]=1;np++;pre++;pb+=G[gof[nx]].bytes;link=max(link,now)+G[gof[nx]].bytes/rate;arr[k]=link;}
  double a=t+A;stall+=max(0.,max(ready,now)-a);t=max(max(a,ready),now)+M;}
 printf("gpu %.0f ranks %2d max %2d: demand/tok %.1f pre/tok %.1f used %.0f%% MiB/tok %.0f | %.2f ms/tok = %.1f tok/s, stall %.2f ms\n",gmib,ranks,maxp,(double)dem/tok,(double)pre/tok,100.*used/max<int64_t>(1,pre),(db+pb)/1048576/tok,t/1000/tok,1000*tok/t,stall/1000/tok);}
