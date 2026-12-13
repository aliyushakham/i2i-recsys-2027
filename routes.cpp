// Time-directed co-interactions. All timestamps are integral seconds before export.
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <tuple>
using namespace std;
struct Event { int user,item,cat,reg,t,kind; };
struct Query { int user,item,cut,lo,hi; };
struct Stat {
    int count=0,msg=0,fav=0,first=0,last=-3000000,tail=-1,days=0,lastmsg=-3000000;
    float recent=0,hour=0,six=0,day=0,month=0,now=0,early=0,old=0,demand=0;
};
struct Seed {int id,at,kind; double w;};
static inline bool group(const Event& a,const Event& b){
 return a.user==b.user && a.cat==b.cat && a.reg==b.reg;
}
static constexpr int D=86400;
extern "C" int traces(int n,Event* events,int nq,Query *q,int *cand,float *out,int width){
    if(width!=53) return -1;
    unordered_map<int,int> index;
    index.reserve(n/2+1);
    auto code=[&](int i){return index.emplace(i,int(index.size())).first->second;};
    sort(events,events+n,[](const Event&a,const Event&b){
       return tie(a.cat,a.reg,a.user,a.t,a.kind,a.item)<tie(b.cat,b.reg,b.user,b.t,b.kind,b.item);
    });
    for(int j=0;j<n;j++) events[j].item=code(events[j].item);
    for(int j=0;j<nq;j++){q[j].item=code(q[j].item);for(int k=q[j].lo;k<q[j].hi;k++) cand[k]=code(cand[k]);}
    int m=index.size();
    index.clear();
    vector<int> prev(n),start(n),finish(n),membership(m,-1),seedmark(m,-1);
    for(int a=0,b=0;a<n;a=b){
        b=a+1;while(b<n && group(events[a],events[b])) b++;
        for(int p=a;p<b;p++){start[p]=a;finish[p]=b;}
    }
    int date=-99999999;
    vector<Stat> stats(m);
    for(int qi=0;qi<nq;qi++){
        Query z=q[qi];
        int cut=z.cut;
        if(cut!=date){
            date=cut;
            fill(stats.begin(),stats.end(),Stat());
            for(int j=0;j<n;j++){
                Event e=events[j];
                if(e.t>=cut)continue;
                int age=cut-e.t;
                auto &s=stats[e.item];
                prev[j]=s.tail;s.tail=j;
                s.first=min(s.first,e.t);s.last=max(s.last,e.t);
                s.count++; s.msg+=e.kind==2; s.fav+=e.kind==1;
                if(e.kind==2)s.lastmsg=max(s.lastmsg,e.t);
                s.month+=expf(-age/(9.f*D))*(1+2*e.kind);
                if(age<=D)s.day++;
                if(age<=6*3600)s.six++;
                if(age<=3600)s.hour++;
                if(age<=900)s.now++;
                if(age<=2*D)s.recent+=(e.kind==2?7:e.kind==1?3:1)*expf(-age/30000.f);
                if(age%D>18*3600)s.early+=1+2*e.kind;
                if(age<=4*D&&age>D)s.old++;
            }
        }
        int end=stats[z.item].tail;
        while(end>=0 && events[end].user!=z.user)end=prev[end];
        if(end<0)return -2;
        int a=start[end],b=finish[end];
        while(b>a && events[b-1].t>=cut)b--;
        vector<Seed> seeds;
        int nummsg=0,numfav=0,lastmsg=-3000000,lastsave=-3000000;
        for(int k=z.lo;k<z.hi;k++)membership[cand[k]]=k;
        for(int j=b-1;j>=a;j--){
            Event e=events[j];int kind=e.kind;
            if(kind==2){nummsg++;lastmsg=max(lastmsg,e.t);}
            if(kind==1){numfav++;lastsave=max(lastsave,e.t);}
            if(seedmark[e.item]>=0){
                auto &v=seeds[seedmark[e.item]];
                v.kind=max(v.kind,e.kind);
                v.w+=.45*exp(-(cut-e.t)/(2.*D))*(1+e.kind);
            }else{
                double w=.15*exp(-(cut-e.t)/(9.*D))+.85*exp(-(cut-e.t)/(1.3*D));
                int gap=j+1<b?events[j+1].t-e.t:0;
                w*=1+.25*(gap>=15&&gap<=240)+1.2*kind;
                seedmark[e.item]=seeds.size();
                seeds.push_back({e.item,j,kind,w});
            }
        }
        sort(seeds.begin(),seeds.end(),[](auto &a,auto &b){return a.w>b.w || (a.w==b.w&&a.at>b.at);});
        for(auto &v:seeds)seedmark[v.id]=-1;
        int L=z.hi-z.lo;
        vector<double> cur(L),con(L);
        vector<int> used;
        int rank=0;
        for(auto seed:seeds){
            int src=seed.id;
            rank++;
            if(rank>32 && src!=z.item)continue;
            int degree=stats[src].count;
            double prior=seed.w / pow(4.+degree,.55);
            int next=stats[src].tail;
            for(int p=next;p>=0;p=prev[p]){
                const Event &e=events[p];
                if(e.user==z.user)continue;
                int lo=max(start[p],p-26),hi=min(finish[p],p+27);
                const double recency=exp((e.t-cut)/(8.*D));
                double power=prior*recency*(1.+.8*e.kind);
                for(int at=lo;at<hi;at++){
                    auto &h=events[at];
                    if(h.t>=cut || h.item==src)continue;
                    int k=membership[h.item];if(k<0)continue;
                    int gap=abs(h.t-e.t);if(gap>2*D)continue;
                    int lag=abs(p-at);
                    double near=power/(1+.24*lag);
                    double sim=near*(.15+.85*exp(-gap/1700.));
                    float *v=out+(size_t)k*width;
                    int ix=k-z.lo;
                    if(cur[ix]==0)used.push_back(ix);
                    cur[ix]+=sim;
                    v[0]+=sim;v[1]+=sim*(at>p);
                    v[2]+=near*(at<p);v[3]+=sim*(lag==1);
                    v[4]+=sim*(gap<90);v[5]+=near*(gap>3600);
                    v[6]+=sim*(src==z.item);
                    v[7]+=sim*(e.kind==2);v[8]+=sim*(seed.kind==2);
                    v[9]+=sim*(seed.kind==1);v[10]+=sim*(h.kind==1);
                    v[11]+=sim*(e.kind==1 && h.kind==1);
                    v[12]+=sim*(cut-h.t<=D);
                    v[13]+=sim*(rank<=4);
                    v[14]=max(v[14],float(sim));
                    if(h.kind==2){
                        v[15]+=near;v[16]+=near*(at>p);v[17]+=sim;
                        v[18]+=near*(src==z.item);v[19]+=near*(seed.kind==2);
                        v[20]+=near*(e.kind==2);v[21]+=near*(h.t-e.t>1800);
                        v[22]+=near*(cut-h.t<=2*D);
                        v[23]+=near*(lag<=3);con[ix]+=near;
                    }
                }
            }
            for(int ix:used){
                float *v=out+(size_t)(ix+z.lo)*width;
                v[24]++;v[25]+=seed.w;v[26]+=con[ix]>0;
                v[27]=max(v[27],float(cur[ix]));v[28]=max(v[28],float(con[ix]));
                v[29]+=sqrt(cur[ix]);cur[ix]=con[ix]=0;
            }
            used.clear();
        }
        for(int k=z.lo;k<z.hi;k++){
            int id=cand[k];auto &s=stats[id];auto &anc=stats[z.item];
            float *v=out+(size_t)k*width;
            v[30]=v[0]/powf(3+s.count,.4);
            v[31]=(v[0]+4*v[15]+2*v[8]+v[10]) / powf(3+s.count,.32);
            v[32]=v[15]/(.005+v[0]);v[33]=v[1]/(.0001+v[0]);v[34]=v[3]/(.0001+v[0]);
            v[35]=s.day;v[36]=s.six;v[37]=s.hour;v[38]=s.now;
            v[39]=(s.day+.5)/(1+s.old);v[40]=s.early/(s.count+5);
            v[41]=s.recent/(1+s.month);v[42]=(s.msg+.25)/(s.count+9.);
            v[43]=abs(s.first-anc.first)/3600.;v[44]=log((s.month+1)/(anc.month+1));
            v[45]=nummsg;v[46]=numfav;v[47]=(cut-lastmsg)/3600.;
            v[48]=(cut-lastsave)/3600.;v[49]=(cut-s.lastmsg)/3600.;
            v[50]=s.msg;v[51]=s.fav;
            v[52]=s.recent/(1+powf(s.count,.4));
            membership[id]=-1;
        }
    }
    return 0;
}
