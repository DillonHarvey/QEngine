#pragma once
// CPU-only immutable disk objects and atomic checkpoint manifests. One writer owns
// the directory. Readers take a shared lease; the writer never touches GPU state.
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <vector>

namespace kvd2 {
// SHA-256 (FIPS 180-4); streaming, no external dependency. All lengths in bytes.
class Sha256 {
    uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint64_t count = 0;
    unsigned char tail[64]{};
    size_t used = 0;
    void block(const unsigned char* p) {
        static constexpr uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        uint32_t w[64];
        for(int i=0;i<16;++i) w[i]=(uint32_t(p[4*i])<<24)|(uint32_t(p[4*i+1])<<16)|(uint32_t(p[4*i+2])<<8)|p[4*i+3];
        for(int i=16;i<64;++i) {
            const uint32_t a=w[i-15], b=w[i-2];
            w[i]=w[i-16]+(std::rotr(a,7)^std::rotr(a,18)^(a>>3))+w[i-7]+(std::rotr(b,17)^std::rotr(b,19)^(b>>10));
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],z=h[7];
        for(int i=0;i<64;++i) {
            uint32_t t=z+(std::rotr(e,6)^std::rotr(e,11)^std::rotr(e,25))+((e&f)^(~e&g))+k[i]+w[i];
            uint32_t u=(std::rotr(a,2)^std::rotr(a,13)^std::rotr(a,22))+((a&b)^(a&c)^(b&c));
            z=g;g=f;f=e;e=d+t;d=c;c=b;b=a;a=t+u;
        }
        const uint32_t v[]={a,b,c,d,e,f,g,z}; for(int i=0;i<8;++i) h[i]+=v[i];
    }
public:
    void add(const void* data,size_t n) {
        if(!n) return;
        const auto* p=static_cast<const unsigned char*>(data); count+=n;
        if(used) { size_t k=std::min(n,64-used); memcpy(tail+used,p,k); used+=k;p+=k;n-=k; if(used==64){block(tail);used=0;} }
        while(n>=64){block(p);p+=64;n-=64;}
        if(n){memcpy(tail,p,n);used=n;}
    }
    std::string finish() {
        const uint64_t bits=count*8;
        unsigned char pad[128]={0x80}; size_t n=used<56?56-used:120-used;
        for(int i=0;i<8;++i) pad[n+i]=static_cast<unsigned char>(bits>>(56-8*i));
        add(pad,n+8);
        static constexpr char hex[]="0123456789abcdef";
        std::string out; out.reserve(64);
        for(uint32_t x:h) for(int j=28;j>=0;j-=4) out+=hex[(x>>j)&15];
        return out;
    }
};
inline std::string digest(const void* p,size_t n){Sha256 s;s.add(p,n);return s.finish();}
inline std::string digest(const std::string& s){return digest(s.data(),s.size());}
inline bool hex64(const std::string& s){return s.size()==64&&s.find_first_not_of("0123456789abcdef")==std::string::npos;}
struct Ref {
    std::string domain, hash;
    uint64_t size=0;
    std::string name() const {return "o-"+domain+"-"+hash+".blk";}
    bool valid() const {return hex64(domain)&&hex64(hash)&&size>0;}
    bool operator==(const Ref&) const=default;
};
struct Input {std::string domain; const void* data; size_t size;};
struct Manifest {std::vector<char> metadata;std::vector<Ref> refs;};
enum class Stage { ObjectsDurable, ManifestDurable };
struct Result {
    bool committed=false,unchanged=false;
    int error=0;
    uint64_t new_payload=0,reused_payload=0,metadata_bytes=0,used=0;
    std::vector<std::string> evicted;
};
inline std::string manifest_name(const std::string& key){return "m-"+digest(key)+".qfm";}
inline bool is_manifest(const std::string& n){return n.size()==70&&n.starts_with("m-")&&n.ends_with(".qfm")&&hex64(n.substr(2,64));}
inline bool is_object(const std::string& n){return n.size()==135&&n.starts_with("o-")&&n[66]=='-'&&n.ends_with(".blk")&&hex64(n.substr(2,64))&&hex64(n.substr(67,64));}
inline void put64(std::vector<char>& v,uint64_t n){for(int i=0;i<8;++i)v.push_back(static_cast<char>(n>>(8*i)));}
inline uint64_t get64(const char* p){uint64_t v=0;for(int i=0;i<8;++i)v|=uint64_t(static_cast<unsigned char>(p[i]))<<(8*i);return v;}
constexpr size_t max_manifest=128u<<20, max_refs=1u<<18;
inline std::vector<char> encode(const Manifest& m){
    if(m.refs.size()>max_refs||m.metadata.size()>max_manifest||m.metadata.size()+m.refs.size()*136+88>max_manifest)throw std::length_error("KV manifest too large");
    std::vector<char> v={'Q','F','K','C','A','S','0','1'};put64(v,m.metadata.size());put64(v,m.refs.size());
    for(const auto& r:m.refs){if(!r.valid())throw std::invalid_argument("invalid KV object ref");v.insert(v.end(),r.domain.begin(),r.domain.end());v.insert(v.end(),r.hash.begin(),r.hash.end());put64(v,r.size);}
    v.insert(v.end(),m.metadata.begin(),m.metadata.end());const auto h=digest(v.data(),v.size());v.insert(v.end(),h.begin(),h.end());return v;
}
inline bool decode(const std::vector<char>& v,Manifest& out){
    if(v.size()<88||v.size()>max_manifest||memcmp(v.data(),"QFKCAS01",8))return false;
    uint64_t n=get64(v.data()+8),k=get64(v.data()+16);
    if(k>max_refs||n>max_manifest||24+k*136+n+64!=v.size())return false;
    if(digest(v.data(),v.size()-64)!=std::string(v.end()-64,v.end()))return false;
    Manifest m; size_t p=24;
    for(uint64_t i=0;i<k;++i,p+=136){Ref r{std::string(v.data()+p,64),std::string(v.data()+p+64,64),get64(v.data()+p+128)};if(!r.valid())return false;m.refs.push_back(std::move(r));}
    m.metadata.assign(v.begin()+p,v.end()-64);out=std::move(m);return true;
}
class Fd {
    int fd_=-1;
public:
    explicit Fd(int f=-1):fd_(f){} ~Fd(){if(fd_>=0)close(fd_);} Fd(const Fd&)=delete;Fd& operator=(const Fd&)=delete;
    int get()const{return fd_;} explicit operator bool()const{return fd_>=0;}
};
inline bool io_all(int fd,void* p,size_t n,bool write){auto* b=static_cast<char*>(p);while(n){ssize_t k=write?::write(fd,b,std::min(n,size_t(16)<<20)) : ::read(fd,b,std::min(n,size_t(16)<<20));if(k<0&&errno==EINTR)continue;if(k<=0){if(k==0)errno=EIO;return false;}b+=k;n-=size_t(k);}return true;}

class Store {
    Fd dir_,lock_;
    uint64_t budget_,reserve_,serial_=0;
    mutable std::shared_mutex mu_;
    struct File {uint64_t bytes=0, size=0;timespec time{};};
    struct Entry {File file;Manifest m;};
    struct Scan {std::map<std::string,File> files;std::map<std::string,Entry> manifests;uint64_t used=0;};
    // The cache owns this directory exclusively. Do not follow symlinks or touch unknown names.
    static int open_root(const std::string& p){if(mkdir(p.c_str(),0700)<0&&errno!=EEXIST)return -1;int fd=open(p.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);if(fd<0)return -1;struct stat s{};if(fstat(fd,&s)<0||s.st_uid!=geteuid()||(s.st_mode&077)!=0){close(fd);errno=EACCES;return -1;}return fd;}
    static uint64_t rounded(uint64_t n){return n>UINT64_MAX-4095?UINT64_MAX:(n+4095)&~uint64_t(4095);}
    bool stat_file(const std::string& n,File& out)const{struct stat s{};if(fstatat(dir_.get(),n.c_str(),&s,AT_SYMLINK_NOFOLLOW)<0||!S_ISREG(s.st_mode)||s.st_size<0)return false;out={std::max(rounded(uint64_t(s.st_size)),uint64_t(s.st_blocks)*512),uint64_t(s.st_size),s.st_mtim};return true;}
    bool load_manifest(const std::string& n,Manifest& out)const{
        if(!is_manifest(n))return false;
        Fd f(openat(dir_.get(),n.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));struct stat s{};
        if(!f||fstat(f.get(),&s)<0||!S_ISREG(s.st_mode)||s.st_size<88||uint64_t(s.st_size)>max_manifest)return false;
        std::vector<char> v(size_t(s.st_size));return io_all(f.get(),v.data(),v.size(),false)&&decode(v,out);
    }
    Scan scan()const{
        Scan s;int d=openat(dir_.get(),".",O_RDONLY|O_DIRECTORY|O_CLOEXEC);if(d<0)throw std::runtime_error("KV directory scan failed");
        DIR* dp=fdopendir(d);if(!dp){close(d);throw std::runtime_error("KV directory scan failed");}
        try {for(;;){errno=0;auto* e=readdir(dp);if(!e){if(errno)throw std::runtime_error("KV directory read failed");break;}std::string n=e->d_name; if(!is_manifest(n)&&!is_object(n))continue;File f;if(!stat_file(n,f))throw std::runtime_error("invalid KV store entry: "+n);if(f.bytes>UINT64_MAX-s.used)throw std::overflow_error("KV disk size");s.used+=f.bytes;s.files.emplace(n,f);if(is_manifest(n)){Manifest m;if(!load_manifest(n,m))throw std::runtime_error("unreadable KV manifest: "+n);s.manifests.emplace(n,Entry{f,std::move(m)});}}}catch(...){closedir(dp);throw;}closedir(dp);return s;
    }
    bool remove(const std::string& n){return unlinkat(dir_.get(),n.c_str(),0)==0||errno==ENOENT;}
    bool sync_dir(){return fsync(dir_.get())==0;}
    static std::set<std::string> reachable(const Scan& s){std::set<std::string> live;for(const auto& [n,e]:s.manifests)for(const auto& r:e.m.refs)live.insert(r.name());return live;}
    bool gc(const Scan& s,const std::set<std::string>& keep={}){
        auto live=reachable(s);live.insert(keep.begin(),keep.end());
        // Manifest removals must be durable before any referenced object is removed.
        if(!sync_dir())return false;
        for(const auto& [n,f]:s.files)if(is_object(n)&&!live.contains(n)&&!remove(n))return false;
        return sync_dir();
    }
    bool read_object_unlocked(const Ref& r,void* dst,size_t n)const{
        if(!r.valid()||r.size!=n)return false;
        Fd f(openat(dir_.get(),r.name().c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));struct stat s{};
        return f&&fstat(f.get(),&s)==0&&S_ISREG(s.st_mode)&&s.st_size>=0&&uint64_t(s.st_size)==r.size&&io_all(f.get(),dst,n,false)&&digest(dst,n)==r.hash;
    }
    bool verify(const Ref& r)const{
        Fd f(openat(dir_.get(),r.name().c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW));struct stat s{};if(!f||fstat(f.get(),&s)<0||!S_ISREG(s.st_mode)||s.st_size<0||uint64_t(s.st_size)!=r.size)return false;
        Sha256 h;std::vector<char> b(size_t(std::min<uint64_t>(r.size,1u<<20)));uint64_t left=r.size;
        while(left){size_t k=size_t(std::min<uint64_t>(left,b.size()));if(!io_all(f.get(),b.data(),k,false))return false;h.add(b.data(),k);left-=k;}return h.finish()==r.hash;
    }
    bool atomic_write(const std::string& name,const void* p,size_t n,bool replace){
        const std::string tmp=".qfc-"+std::to_string(getpid())+"-"+std::to_string(++serial_)+".part";
        Fd f(openat(dir_.get(),tmp.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600));if(!f)return false;
        bool ok=io_all(f.get(),const_cast<void*>(p),n,true)&&fdatasync(f.get())==0;
        if(ok)ok=replace?renameat(dir_.get(),tmp.c_str(),dir_.get(),name.c_str())==0:linkat(dir_.get(),tmp.c_str(),dir_.get(),name.c_str(),0)==0;
        int err=errno;remove(tmp);if(ok){ok=sync_dir();err=errno;}errno=err;return ok;
    }
    bool enough(uint64_t used,uint64_t need,uint64_t reclaimed=0)const{
        if(used>budget_||need>budget_-used)return false;
        struct statvfs v{};if(fstatvfs(dir_.get(),&v)<0)return false;
        uint64_t free=uint64_t(v.f_bavail)*v.f_frsize;
        return need<=UINT64_MAX-reserve_&&free+std::min(reclaimed,UINT64_MAX-free)>=need+reserve_;
    }
public:
    // The caller creates/owns the parent; this dedicated directory is mode 0700.
    Store(const std::string& dir,uint64_t budget,uint64_t reserve=0):dir_(open_root(dir)),lock_(dir_?openat(dir_.get(),".lock",O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW,0600):-1),budget_(budget),reserve_(reserve){
        if(!dir_||!lock_||flock(lock_.get(),LOCK_EX|LOCK_NB)<0)throw std::runtime_error("cannot lock KV v2 directory");
        // A process killed mid-write may leave an unpublished temporary object.
        int d=openat(dir_.get(),".",O_RDONLY|O_DIRECTORY|O_CLOEXEC);if(d<0)throw std::runtime_error("cannot scan KV v2 directory");DIR* dp=fdopendir(d);if(!dp){close(d);throw std::runtime_error("cannot scan KV v2 directory");}
        while(auto* e=readdir(dp)){std::string n=e->d_name;if(n.starts_with(".qfc-")&&n.ends_with(".part"))remove(n);}closedir(dp);
        if(!gc(scan()))throw std::runtime_error("KV v2 recovery failed");
    }
    using Lease=std::shared_lock<std::shared_mutex>;
    Lease lease()const{return Lease(mu_);}
    // Hold a lease across an entire multi-object restore (not on the scheduler thread).
    bool read_manifest(const Lease&,const std::string& n,Manifest& m)const{return load_manifest(n,m);}
    bool read_object(const Lease&,const Ref& r,void* p,size_t n)const{return read_object_unlocked(r,p,n);}
    std::vector<std::string> list(const Lease&)const{auto s=scan();std::vector<std::string> v;for(const auto& [n,e]:s.manifests)v.push_back(n);return v;}
    uint64_t used(const Lease&)const{return scan().used;}
    // Commit a manifest only after every referenced object is durable. All eviction
    // is manifest-first; shared objects are reclaimed only after their last ref.
    // The old checkpoint and the incoming objects are protected before publication.
    Result commit(const std::string& name,const std::vector<char>& metadata,const std::vector<Input>& in,const std::string& old={},void (*phase)(Stage)=nullptr){
        Result r;auto fail=[&](int e){r.error=e?e:EIO;return r;};
        if(!is_manifest(name)||(!old.empty()&&!is_manifest(old))||in.size()>max_refs)return fail(EINVAL);
        Manifest m;m.metadata=metadata;std::map<std::string,size_t> unique;
        for(size_t i=0;i<in.size();++i){const auto& b=in[i];if(!b.size||!b.data)return fail(EINVAL);Ref x{digest(b.domain),digest(b.data,b.size),b.size};m.refs.push_back(x);unique.try_emplace(x.name(),i);}
        auto bytes=encode(m);std::unique_lock guard(mu_);
        auto s=scan();std::set<std::string> keep;std::map<std::string,size_t> missing;uint64_t need=rounded(bytes.size());
        for(const auto& [n,i]:unique){keep.insert(n);if(verify(m.refs[i]))r.reused_payload+=in[i].size;else{missing.emplace(n,i);uint64_t add=rounded(in[i].size);if(add>UINT64_MAX-need)return fail(EOVERFLOW);need+=add;}}
        Manifest prev;if(missing.empty()&&load_manifest(name,prev)&&prev.refs==m.refs&&prev.metadata==m.metadata){r.committed=r.unchanged=true;r.used=s.used;return r;}
        // Simulate the eviction before deleting anything, including orphaned objects.
        Scan remaining=s;std::vector<std::string> victims;auto prune=[&]{auto live=reachable(remaining);live.insert(keep.begin(),keep.end());for(auto it=remaining.files.begin();it!=remaining.files.end();){if(is_object(it->first)&&!live.contains(it->first)){remaining.used-=it->second.bytes;it=remaining.files.erase(it);}else ++it;}};prune();
        while(!enough(remaining.used,need,s.used-remaining.used)){
            auto v=remaining.manifests.end();for(auto it=remaining.manifests.begin();it!=remaining.manifests.end();++it){if(it->first==name||it->first==old)continue;const auto t=it->second.file.time;if(v==remaining.manifests.end()||t.tv_sec<v->second.file.time.tv_sec||(t.tv_sec==v->second.file.time.tv_sec&&t.tv_nsec<v->second.file.time.tv_nsec))v=it;}
            if(v==remaining.manifests.end())return fail(ENOSPC);
            victims.push_back(v->first);remaining.used-=v->second.file.bytes;remaining.files.erase(v->first);remaining.manifests.erase(v);prune();
        }
        for(const auto& v:victims){if(!remove(v))return fail(errno);r.evicted.push_back(v);}if(!gc(scan(),keep))return fail(errno);
        // Reserve enough for a replacement as well as its old on-disk inode.
        s=scan();if(!enough(s.used,need))return fail(ENOSPC);
        for(const auto& [n,i]:missing){File f;bool replace=stat_file(n,f);if(!atomic_write(n,in[i].data,in[i].size,replace))return fail(errno);r.new_payload+=in[i].size;}
        if(phase)phase(Stage::ObjectsDurable);
        if(!atomic_write(name,bytes.data(),bytes.size(),true))return fail(errno);
        if(phase)phase(Stage::ManifestDurable);
        r.committed=true;r.metadata_bytes=bytes.size();
        if(!old.empty()&&old!=name&&remove(old))r.evicted.push_back(old);
        // Failure here may leave harmless orphan objects; the new manifest is durable.
        if(!gc(scan()))r.error=errno?errno:EIO;
        r.used=scan().used;return r;
    }
};
} // namespace kvd2
