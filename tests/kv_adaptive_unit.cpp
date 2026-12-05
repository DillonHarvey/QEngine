// CPU-only: estimates, conservative switching, online samples, archive sizes.
#include "flash/kv_adaptive.h"
#include <cstdio>
#include <cstdlib>
using namespace kvadaptive;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); std::exit(1); } } while (0)
static kvd::BlobMeta blob(int kind,int a,int b,uint64_t n) {
    kvd::BlobMeta x;x.kind=kind;x.a=a;x.b=b;x.size={n,n};return x;
}
static Model calibrated(double rows_ms=1.,double host_mib_ms=10.,double disk_mib_ms=1.) {
    Model m;
    for(int i=0;i<2;++i) {
        m.observe_prefill(1000,1000/rows_ms);
        m.observe_host(100u<<20,100/host_mib_ms);
        m.observe_disk(100u<<20,100/disk_mib_ms);
    }
    return m;
}
int main() {
    Rate r;r.observe(0,1);r.observe(1,0);r.observe(NAN,1);r.observe(1,INFINITY);CHECK(!r.samples);
    r.observe(100,10);CHECK(!r.ready());CHECK(r.per_ms==10.);
    r.observe(100,10);CHECK(r.ready());CHECK(r.per_ms==10.);
    r.observe(1000000,1);CHECK(r.per_ms==12.5); // capped fast outlier
    r.observe(1,1000);CHECK(r.per_ms==10.9375); // capped slow outlier
    Model m; m.observe_prefill(127,100);m.observe_host(100,1);m.observe_disk(100,1);CHECK(!m.memory_ready()&&!m.disk_ready());
    const Candidate fresh{},live{Tier::Live,4000},ram{Tier::Host,8000,1ull<<30},disk{Tier::Disk,16000,2ull<<30,2ull<<30};
    CHECK(!m.prefer(fresh,ram));CHECK(!m.prefer(disk,ram));
    m=calibrated();CHECK(m.memory_ready()&&m.disk_ready());
    CHECK(m.prefer(ram,live));CHECK(m.prefer(live,fresh));CHECK(m.prefer(disk,ram));
    CHECK(!m.prefer(ram,disk));CHECK(!m.prefer(live,live));
    CHECK(m.wait_budget_ms(disk,ram)>0.&&std::isfinite(m.wait_budget_ms(disk,ram)));
    auto slow=calibrated(10.,.1,.01);CHECK(slow.prefer(fresh,ram));CHECK(slow.prefer(live,ram));CHECK(!slow.prefer(disk,live));
    CHECK(slow.wait_budget_ms(disk,live)==0.);
    auto small=calibrated();CHECK(!small.prefer(Candidate{Tier::Live,10},fresh));
    CHECK(!small.prefer(Candidate{Tier::Host,8000,1ull<<30,0,false},fresh));
    CHECK(!small.prefer(fresh,Candidate{Tier::Device,8000,0,0,false}));
    CHECK(small.saved_ms(Candidate{Tier::Host,2000,10ull<<20})>small.saved_ms(Candidate{Tier::Host,2000,100ull<<20}));
    CHECK(small.saved_ms(Candidate{Tier::Disk,8000,1ull<<30,1ull<<30})<small.saved_ms(ram));
    kvd::Meta meta;meta.ng=2;meta.toks.resize(8192);meta.kv_n=8192;
    meta.blobs={blob(kvd::KV_SEG,0,4096,100),blob(kvd::KV_SEG,4096,8192,200),
        blob(kvd::CK_STATE,2048,0,32),blob(kvd::CK_STATE,4096,0,64),blob(kvd::END_STATE,8192,0,96)};
    auto a=disk_cost(meta,4096,false);CHECK(a.valid);CHECK(a.read==328&&a.copy==328&&a.allocation==16384);
    auto b=disk_cost(meta,2048,false);CHECK(b.valid&&b.read==264&&b.copy==264);
    auto c=disk_cost(meta,8192,true);CHECK(c.valid&&c.read==984&&c.copy==792&&c.allocation==40960);
    CHECK(!disk_cost(meta,8192,false).valid);CHECK(!disk_cost(meta,4096,true).valid);
    CHECK(!disk_cost(meta,0,false).valid);CHECK(!disk_cost(meta,8193,false).valid);
    auto bad=meta;bad.blobs[0].a=1;CHECK(!disk_cost(bad,4096,false).valid);
    bad=meta;bad.blobs[0].size[0]=UINT64_MAX;CHECK(!disk_cost(bad,4096,false).valid);
    bad=meta;bad.blobs[0].size.pop_back();CHECK(!disk_cost(bad,4096,false).valid);
    bad=meta;bad.kv_n=1024;CHECK(!disk_cost(bad,2048,false).valid);
    uint64_t n=UINT64_MAX-1;CHECK(!add(n,2)&&n==UINT64_MAX-1);CHECK(!round_add(n,1));
    std::printf("kv_adaptive_unit: %d checks passed\n",checks);
}
