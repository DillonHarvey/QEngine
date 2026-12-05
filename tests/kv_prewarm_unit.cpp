// CPU-only prewarm candidate, byte-budget and cancellable storage read tests.
#include "flash/kv_prewarm.h"
#include "flash/kv_dedup.h"
#include <filesystem>
#include <cstdlib>
using namespace kvd;
static int checks=0;
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); exit(1); } } while (0)
static BlobMeta blob(int kind,int a,int b,int tag,int pend,uint64_t size){BlobMeta m;m.kind=kind;m.a=a;m.b=b;m.st_kind=tag;m.pend=pend;m.size={size,size};return m;}
static Meta sample(){Meta m;m.fp="fp";m.ng=2;m.toks.resize(10000,4);m.kv_n=9000;
    m.blobs={blob(KV_SEG,0,4096,0,0,4096),blob(CK_STATE,4096,0,10,0,4096),
             blob(KV_SEG,4096,8192,0,0,4096),blob(CK_STATE,8192,0,1,0,4096),
             blob(KV_SEG,8192,9000,0,0,4096),blob(CK_STATE,9000,0,9,0,4096)};return m;}
int main(){
    auto m=sample();
    CHECK(kvwarm::choose(m,2048,1<<20).pos==8192);
    CHECK(kvwarm::choose(m,2048,1<<20).bytes==24576);
    CHECK(kvwarm::choose(m,2048,16384).pos==4096);
    CHECK(kvwarm::choose(m,2048,16383).pos==0);
    CHECK(kvwarm::choose(m,9000,1<<20).pos==0);
    CHECK(kvwarm::choose(m,2048,0).pos==0);
    auto copy=m;copy.steer="steered";CHECK(kvwarm::choose(copy,2048,1<<20).pos==0);
    copy=m;copy.blobs[3].pend=1;CHECK(kvwarm::choose(copy,2048,1<<20).pos==4096);
    copy=m;copy.blobs[1].pend=1;copy.blobs[3].pend=1;CHECK(kvwarm::choose(copy,2048,1<<20).pos==0);
    copy=m;copy.blobs[2].a=5000;CHECK(kvwarm::choose(copy,2048,1<<20).pos==4096);
    copy=m;copy.blobs[0].a=1;CHECK(kvwarm::choose(copy,2048,1<<20).pos==0);
    copy=m;copy.kv_n=4096;CHECK(kvwarm::choose(copy,2048,1<<20).pos==4096);
    copy=m;copy.toks.resize(4096);CHECK(kvwarm::choose(copy,2048,1<<20).pos==0);
    copy=m;copy.blobs[0].size[0]=UINT64_MAX;CHECK(kvwarm::choose(copy,2048,UINT64_MAX).pos==0);
    copy=m;copy.blobs[0].size.pop_back();CHECK(kvwarm::choose(copy,2048,1<<20).pos==0);
    copy=m;copy.blobs.push_back(blob(CK_STATE,8192,0,3,1,4096));CHECK(kvwarm::choose(copy,2048,1<<20).pos==4096);
    copy=m;copy.blobs[2].a=3000;CHECK(kvwarm::choose(copy,2048,1<<20).pos==8192);
    uint64_t total=0;CHECK(kvwarm::add_rounded(total,1,4096)&&total==4096);CHECK(!kvwarm::add_rounded(total,1,4096));
    char temp[]="/tmp/qe-kv-warm-XXXXXX";char* root=mkdtemp(temp);CHECK(root);
    {
        std::string path=std::string(root)+"/data";std::vector<char> data(16384,'x'),out(data.size(),'z');
        int fd=open(path.c_str(),O_CREAT|O_RDWR|O_CLOEXEC,0600);CHECK(fd>=0);CHECK(write_all(fd,data.data(),data.size()));
        std::atomic<bool> cancel{true};CHECK(!read_all(fd,out.data(),out.size(),0,&cancel));CHECK(out.front()=='z');
        cancel=false;CHECK(read_all(fd,out.data(),out.size(),0,&cancel));CHECK(out==data);close(fd);
        DedupStore store(root,1<<20,0);CHECK(store.recover());Job j;j.path=std::string(root)+"/prefix.qfk";j.m.fp="fp";j.m.ng=1;j.m.toks={1,2,3};j.m.kv_n=3;
        auto b=blob(KV_SEG,0,3,0,0,data.size());b.size.resize(1);j.m.blobs={b};j.ptr={{data.data()}};int err=0;CHECK(store.write(j,nullptr,err));
        auto lease=store.pin(j.path,j.m);CHECK(lease);cancel=true;CHECK(!store.read_external(j.m,0,0,out.data(),&cancel));cancel=false;
        CHECK(store.read_external(j.m,0,0,out.data(),&cancel));CHECK(out==data);CHECK(!store.drop(j.path));
    }
    std::filesystem::remove_all(root);printf("kv_prewarm_unit: %d checks passed\n",checks);
}
