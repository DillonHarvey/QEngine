// CPU-only coverage of the actual native manifest/CAS store and writer.
#include "flash/kv_dedup.h"
#include <filesystem>
#include <cstdlib>
#include <sys/resource.h>
#include <signal.h>
#include <sys/wait.h>
using namespace kvd;
static int checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); exit(1); } } while (0)
struct Temp {
    std::string path;
    Temp() { char b[]="/tmp/qe-kv-cas-XXXXXX"; char* p=mkdtemp(b); CHECK(p); path=p; }
    ~Temp() { std::filesystem::remove_all(path); }
};
static std::vector<char> bytes(size_t n, unsigned seed) {
    std::vector<char> v(n);
    for (auto& c:v) { seed=seed*1664525u+1013904223u; c=(char)(seed>>24); }
    return v;
}
static Job job(const std::string& path, int id, const std::vector<char>& common,
               const std::vector<char>& suffix, const std::vector<char>& state) {
    Job j; j.key=id; j.path=path; j.m.fp="model-A"; j.m.toks={1,2,3,id}; j.m.kv_n=4; j.m.ng=2;
    BlobMeta a; a.kind=KV_SEG; a.a=0; a.b=3; a.size={common.size(),common.size()};
    BlobMeta b; b.kind=KV_SEG; b.a=3; b.b=4; b.size={suffix.size(),0};
    BlobMeta s; s.kind=CK_STATE; s.a=3; s.st_kind=10; s.size={state.size(),0};
    j.m.blobs={a,b,s}; j.ptr={{common.data(),common.data()},{suffix.data(),nullptr},{state.data(),nullptr}};
    return j;
}
static void verify(DedupStore& store, const Job& j) {
    Meta m;
    CHECK(read_header(j.path,j.m.fp,m,nullptr,true)==RD_OK);
    CHECK(m.external && m.toks==j.m.toks && m.blobs[2].st_kind==10);
    CHECK(read_header(j.path,"other",m,nullptr,true)==RD_OTHER);
    CHECK(read_header(j.path,j.m.fp,m)==RD_NOT_OURS);
    CHECK(read_header(j.path,j.m.fp,m,nullptr,true)==RD_OK);
    auto lease=store.pin(j.path,m); CHECK(lease);
    for (size_t i=0;i<m.blobs.size();++i) for(int r=0;r<m.ng;++r) {
        std::vector<char> got(m.blobs[i].size[r]);
        CHECK(store.read_external(m,i,r,got.data()));
        CHECK(got.empty() || !memcmp(got.data(),j.ptr[i][r],got.size()));
    }
    CHECK(!store.drop(j.path));
}
static void write(DedupStore& s, Job& j) { int err=0; CHECK(s.write(j,nullptr,err)); }
static void flip(const std::string& p) { FILE* f=fopen(p.c_str(),"r+b"); CHECK(f); int c=fgetc(f); rewind(f); fputc(c^1,f); fclose(f); }
int main() {
    const auto common=bytes(256<<10,1), a=bytes(16<<10,2), b=bytes(16<<10,3), state=bytes(4096,4);
    { // two conversation manifests, shared prefix and recurrent state, two identical rank payloads
        Temp t; Job x=job(t.path+"/a.qfk",10,common,a,state), y=job(t.path+"/b.qfk",11,common,b,state);
        { DedupStore s(t.path,1<<20,0); CHECK(s.recover()); write(s,x); write(s,y);
          verify(s,x); verify(s,y); const auto st=s.stats();
          CHECK(st.objects==4 && st.manifests==2 && st.reserved==0);
          CHECK(st.used==common.size()+a.size()+b.size()+state.size()+x.m.data_off+y.m.data_off);
          CHECK(st.logical==x.m.data_off+x.m.total+y.m.data_off+y.m.total);
          CHECK(st.saved==st.logical-st.used);
          printf("two manifests: logical=%llu managed=%llu saved=%llu bytes\n",(unsigned long long)st.logical,(unsigned long long)st.used,(unsigned long long)st.saved);
        }
        // Orphans and abandoned partials are collected without deleting live objects or unrelated files.
        const auto orphan=DedupStore::object_directory(t.path)+"/"+blob_name(123,1);
        { FILE* f=fopen(orphan.c_str(),"wb"); CHECK(f); fputc('a',f); fclose(f); }
        { FILE* f=fopen((orphan+".part").c_str(),"wb"); CHECK(f); fclose(f); }
        { FILE* f=fopen((t.path+"/unknown.txt").c_str(),"wb"); CHECK(f); fclose(f); }
        DedupStore s(t.path,1<<20,0); CHECK(s.recover()); CHECK(!std::filesystem::exists(orphan));
        CHECK(!std::filesystem::exists(orphan+".part")); CHECK(std::filesystem::exists(t.path+"/unknown.txt"));
        verify(s,x); verify(s,y); CHECK(s.drop(x.path)); CHECK(s.stats().objects==3); verify(s,y);
        CHECK(s.drop(y.path)); CHECK(s.stats().used==0 && s.stats().objects==0);
    }
    { // A logical archive larger than budget can fit when its physical objects fit.
        Temp t; DedupStore s(t.path,310<<10,0); CHECK(s.recover());
        auto x=job(t.path+"/a.qfk",10,common,a,state), y=job(t.path+"/b.qfk",11,common,b,state);
        write(s,x); write(s,y); CHECK(s.stats().manifests==2 && s.stats().logical>310*1024);
        auto lease=s.pin(x.path,x.m); CHECK(lease);
        auto c=bytes(48<<10,5); auto z=job(t.path+"/c.qfk",12,common,c,state);
        // With one manifest leased, even evicting the other cannot make room.
        int err=0; CHECK(!s.write(z,nullptr,err) && err==ENOSPC); CHECK(s.stats().manifests==2);
        lease.reset(); CHECK(s.write(z,nullptr,err)); CHECK(s.stats().used<=310*1024);
        CHECK(s.stats().manifests>=1); verify(s,z);
        auto huge=bytes(1<<20,6); auto too=job(t.path+"/huge.qfk",13,huge,a,state);
        auto before=s.stats(); CHECK(!s.write(too,nullptr,err) && err==ENOSPC); CHECK(s.stats().manifests==before.manifests);
    }
    { // legacy flat archive still readable/accounted; v3 format not accepted by flat reader
        Temp t; auto x=job(t.path+"/old.qfk",10,common,a,state); int err=0;
        CHECK(write_file(x,nullptr,err));
        auto legacy=std::filesystem::file_size(x.path);
        DedupStore s(t.path,2<<20,0); CHECK(s.recover()); CHECK(s.stats().used==legacy && s.stats().objects==0);
        auto y=job(t.path+"/new.qfk",11,common,b,state); write(s,y); verify(s,y);
        CHECK(s.stats().used>=legacy); CHECK(s.drop(x.path)); verify(s,y);
    }
    { // corrupted blob never read or shared; missing blob removes affected manifests at restart
        Temp t; auto x=job(t.path+"/a.qfk",10,common,a,state), y=job(t.path+"/b.qfk",11,common,b,state);
        std::string bad;
        { DedupStore s(t.path,1<<20,0); CHECK(s.recover()); write(s,x);
          bad=DedupStore::object_directory(t.path)+"/"+blob_name(x.m.blobs[0].hash[0],common.size()); flip(bad);
          auto lease=s.pin(x.path,x.m); CHECK(lease); std::vector<char> got(common.size());
          CHECK(!s.read_external(x.m,0,0,got.data())); lease.reset();
          int err=0; CHECK(!s.write(y,nullptr,err) && err==EILSEQ); CHECK(s.stats().manifests==1 && s.stats().reserved==0);
          CHECK(!std::filesystem::exists(y.path)); CHECK(s.stats().objects==3);
        }
        CHECK(unlink(bad.c_str())==0); DedupStore s(t.path,1<<20,0); CHECK(s.recover()); CHECK(s.stats().used==0); CHECK(!std::filesystem::exists(x.path));
    }
    { // failed/cancelled overwrite keeps old manifest and its objects; writer callback restores after restart
        Temp t; auto x=job(t.path+"/a.qfk",10,common,a,state), y=job(x.path,11,common,b,state);
        DedupStore s(t.path,1<<20,0); CHECK(s.recover()); write(s,x);
        int err=0; std::atomic<bool> cancelled{true}; CHECK(!s.write(y,&cancelled,err)); verify(s,x);
        rlimit old, lim; CHECK(getrlimit(RLIMIT_FSIZE,&old)==0); lim=old; lim.rlim_cur=1024;
        signal(SIGXFSZ,SIG_IGN); CHECK(setrlimit(RLIMIT_FSIZE,&lim)==0);
        CHECK(!s.write(y,nullptr,err)); CHECK(setrlimit(RLIMIT_FSIZE,&old)==0); verify(s,x);
        CHECK(s.stats().reserved==0 && s.stats().manifests==1);
        { Writer w([&](Job& j,const std::atomic<bool>* c,int& e){return s.write(j,c,e);});
          w.push(std::move(y),0); CHECK(w.wait(10)); auto d=w.take_done(); CHECK(d.size()==1 && d[0].ok);
          CHECK(!s.matches(x.path,x.m)); CHECK(s.matches(d[0].path,d[0].m)); CHECK(s.stats().manifests==1);
          CHECK(!s.drop(x.path,&x.m)); CHECK(s.matches(d[0].path,d[0].m)); }
        CHECK(s.stats().objects==3);
    }
    { // Fresh process recovery without normal destruction, then exact read.
        Temp t; auto x=job(t.path+"/crash.qfk",10,common,a,state);
        const pid_t pid=fork(); CHECK(pid>=0);
        if (!pid) {
            DedupStore s(t.path,1<<20,0); int err=0;
            _exit(s.recover() && s.write(x,nullptr,err) ? 0 : 1);
        }
        int status=0; CHECK(waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0);
        DedupStore s(t.path,1<<20,0); CHECK(s.recover()); verify(s,x);
    }
    { // Touch updates LRU; the first, untouched entry is reclaimed.
        Temp t; DedupStore s(t.path,310<<10,0); CHECK(s.recover());
        auto x=job(t.path+"/a.qfk",10,common,a,state), y=job(t.path+"/b.qfk",11,common,b,state);
        write(s,x); write(s,y); s.touch(x.path,x.m);
        auto c=bytes(32<<10,5); auto z=job(t.path+"/c.qfk",12,common,c,state);
        write(s,z); CHECK(s.matches(x.path,x.m)); CHECK(!s.matches(y.path,y.m)); verify(s,z);
    }
    printf("kv_dedup_unit: %d checks passed\n",checks);
}
