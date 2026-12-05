// Native smart CAS retention tests; independent of CUDA.
#include "flash/kv_dedup.h"
#include <filesystem>
#include <cstdlib>
using namespace kvd;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); exit(1); } } while (0)
struct Temp {
    std::string path;
    Temp() { char b[]="/tmp/qe-kv-policy-XXXXXX"; char* p=mkdtemp(b); CHECK(p); path=p; }
    ~Temp() { std::filesystem::remove_all(path); }
};
static std::vector<char> bytes(size_t n,unsigned seed) {
    std::vector<char> v(n);
    for(auto& c:v){seed=seed*1664525u+1013904223u;c=(char)(seed>>24);}return v;
}
static Job job(const std::string& path,int id,const std::vector<char>& data,
               const std::vector<char>& state,std::string fp="active",int tokens=2048) {
    Job j;j.path=path;j.key=id;j.m.fp=std::move(fp);j.m.toks.assign(tokens,id);j.m.kv_n=tokens;j.m.ng=1;
    BlobMeta a;a.kind=KV_SEG;a.a=0;a.b=tokens;a.size={data.size()};
    BlobMeta b;b.kind=CK_STATE;b.a=tokens;b.size={state.size()};
    j.m.blobs={a,b};j.ptr={{data.data()},{state.data()}};return j;
}
static void write(DedupStore& s,Job& j){int err=0;CHECK(s.write(j,nullptr,err));}
int main(){
    using namespace kvpolicy;
    const uint64_t now=100*hour_ns;
    CHECK(decay(16,now-hour_ns,now)==8.);
    CHECK(decay(16,now+hour_ns,now)==16.);
    CHECK(decay(100,now,now)==32.);
    CHECK(decay(NAN,now,now)==0.);
    CHECK(value(false,8192,1,now,32,now,now)==0.);
    CHECK(value(true,8192,1024,now,0,now,now)>value(true,512,1024,now,0,now,now));
    CHECK(value(true,8192,1024,now,0,now,now)>value(true,8192,64<<20,now,0,now,now));
    CHECK(value(true,8192,1024,now-hour_ns,8,now-hour_ns,now)>value(true,8192,1024,now,0,now,now));
    CHECK(value(true,8192,1024,0,32,0,now)<value(true,8192,1024,now,0,now,now));
    const auto a=bytes(64<<10,1),b=bytes(64<<10,2),c=bytes(64<<10,3),state=bytes(1024,4);
    { // Under the same pressure, LRU evicts the oldest; smart retains hot.
        for(bool smart:{false,true}){
            Temp t;DedupStore s(t.path,165<<10,0,smart,"active");CHECK(s.recover());
            auto hot=job(t.path+"/hot.qfk",1,a,state),cold=job(t.path+"/cold.qfk",2,b,state),newer=job(t.path+"/new.qfk",3,c,state);
            write(s,hot);for(int i=0;i<12;++i)s.touch(hot.path,hot.m);
            write(s,cold);write(s,newer);
            CHECK(s.matches(newer.path,newer.m));CHECK(s.matches(hot.path,hot.m)==smart);CHECK(s.matches(cold.path,cold.m)!=smart);
            auto stats=s.policy_stats();CHECK(stats.smart==smart && stats.evictions==1 && stats.reclaimed>0 && stats.touches==12);
            CHECK(stats.hot==(smart?1u:0u));CHECK(s.stats().used<=165*1024);
        }
    }
    { // An incompatible but recent file goes before a compatible older one.
        Temp t;DedupStore s(t.path,165<<10,0,true,"active");CHECK(s.recover());
        auto compatible=job(t.path+"/a.qfk",1,a,state),other=job(t.path+"/b.qfk",2,b,state,"other"),fresh=job(t.path+"/c.qfk",3,c,state);
        write(s,compatible);write(s,other);write(s,fresh);
        CHECK(s.matches(compatible.path,compatible.m));CHECK(!s.matches(other.path,other.m));
    }
    { // A read lease remains authoritative even for a low-value entry.
        Temp t;DedupStore s(t.path,165<<10,0,true,"active");CHECK(s.recover());
        auto hot=job(t.path+"/a.qfk",1,a,state),cold=job(t.path+"/b.qfk",2,b,state,"other"),fresh=job(t.path+"/c.qfk",3,c,state);
        write(s,hot);write(s,cold);auto lease=s.pin(cold.path,cold.m);CHECK(lease);
        for(int i=0;i<10;++i)s.touch(hot.path,hot.m);
        write(s,fresh);CHECK(s.matches(cold.path,cold.m));CHECK(!s.matches(hot.path,hot.m));
        auto second=s.pin(fresh.path,fresh.m);CHECK(second);
        auto d=bytes(96<<10,5);auto too=job(t.path+"/too.qfk",4,d,state);
        int err=0;CHECK(!s.write(too,nullptr,err)&&err==ENOSPC);CHECK(s.policy_stats().refusals==1);CHECK(s.stats().manifests==2);
    }
    { // Shared object refs: eviction targets the large unique object before
      // deleting two cheap aliases, and restart rebuilds the same refs.
        Temp t;auto large=bytes(160<<10,6),incoming=bytes(48<<10,7);
        auto x=job(t.path+"/a.qfk",1,a,state),y=job(t.path+"/b.qfk",2,a,state),z=job(t.path+"/c.qfk",3,large,state),w=job(t.path+"/d.qfk",4,incoming,state);
        {DedupStore s(t.path,270<<10,0,true,"active");CHECK(s.recover());write(s,x);write(s,y);write(s,z);}
        DedupStore s(t.path,270<<10,0,true,"active");CHECK(s.recover());write(s,w);
        CHECK(s.matches(x.path,x.m)&&s.matches(y.path,y.m)&&!s.matches(z.path,z.m));
        CHECK(s.stats().used<=270*1024&&s.policy_stats().evictions==1);
    }
    printf("kv_policy_unit: %d checks passed\n",checks);
}
