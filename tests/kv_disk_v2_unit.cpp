#include "flash/kv_disk_v2.h"
#include <cassert>
#include <signal.h>
// Keep assertions active even when CMake uses a Release build.
#ifdef NDEBUG
#undef NDEBUG
#include <cassert>
#endif
#include <cstdio>
#include <filesystem>
#include <sys/wait.h>
using namespace kvd2;
int main(){
    assert(digest("")=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(digest("abc")=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    char dir[]="/tmp/qengine-v2-XXXXXX";assert(mkdtemp(dir));
    std::vector<char> a(65536,'a'),b(16384,'b'),c(32768,'c'),out(a.size());
    auto A=manifest_name("A"),B=manifest_name("B"),C=manifest_name("C");
    std::vector<Input> one={{"rank0/layout",a.data(),a.size()}},two=one;two.push_back({"rank0/layout",b.data(),b.size()});
    {Store s(dir,1<<20);auto r=s.commit(A,{'1'},one);assert(r.committed&&r.new_payload==a.size());
     r=s.commit(B,{'2'},two,A);assert(r.committed&&r.new_payload==b.size()&&r.reused_payload==a.size());
     r=s.commit(B,{'2'},two);assert(r.committed&&r.unchanged&&!r.new_payload&&!r.metadata_bytes);
     r=s.commit(C,{'3'},one);assert(r.committed&&!r.new_payload);
     auto l=s.lease();Manifest m;assert(!s.read_manifest(l,A,m));assert(s.read_manifest(l,B,m)&&m.refs.size()==2);assert(s.read_object(l,m.refs[0],out.data(),out.size())&&out==a);
    }
    {Store s(dir,1<<20);auto l=s.lease();Manifest m;assert(s.read_manifest(l,C,m)&&s.read_object(l,m.refs[0],out.data(),out.size())&&out==a);}
    {Store s(dir,4096);auto r=s.commit(A,{'4'},{{"x",c.data(),c.size()}},B);assert(!r.committed&&r.error==ENOSPC);auto l=s.lease();Manifest m;assert(s.read_manifest(l,B,m));}
    // A same-size corruption must never restore; a later matching save repairs it.
    std::string obj;{Store s(dir,1<<20);auto l=s.lease();Manifest m;assert(s.read_manifest(l,C,m));obj=m.refs[0].name();}
    int fd=open((std::string(dir)+"/"+obj).c_str(),O_WRONLY);assert(fd>=0);assert(write(fd,"x",1)==1);close(fd);
    {Store s(dir,1<<20);{auto l=s.lease();Manifest m;assert(s.read_manifest(l,C,m));assert(!s.read_object(l,m.refs[0],out.data(),out.size()));}auto r=s.commit(C,{'3'},one);assert(r.committed&&r.new_payload==a.size());}
    // Kill after new objects are durable but before the manifest is published.
    auto D=manifest_name("D");
    pid_t crash=fork();assert(crash>=0);if(!crash){Store s(dir,1<<20);s.commit(D,{'d'},{{"rank0/layout",c.data(),c.size()}},B,[](Stage st){if(st==Stage::ObjectsDurable)kill(getpid(),SIGKILL);});_exit(2);}
    int status;assert(waitpid(crash,&status,0)==crash&&WIFSIGNALED(status)&&WTERMSIG(status)==SIGKILL);
    {Store s(dir,1<<20);auto l=s.lease();Manifest m;assert(!s.read_manifest(l,D,m)&&s.read_manifest(l,B,m));assert(!std::filesystem::exists(std::string(dir)+"/"+Ref{digest("rank0/layout"),digest(c.data(),c.size()),c.size()}.name()));}
    // Kill after manifest publication, before the old manifest is retired.
    crash=fork();assert(crash>=0);if(!crash){Store s(dir,1<<20);s.commit(D,{'d'},{{"rank0/layout",c.data(),c.size()}},B,[](Stage st){if(st==Stage::ManifestDurable)kill(getpid(),SIGKILL);});_exit(2);}
    assert(waitpid(crash,&status,0)==crash&&WIFSIGNALED(status)&&WTERMSIG(status)==SIGKILL);
    {Store s(dir,1<<20);auto l=s.lease();Manifest m;assert(s.read_manifest(l,D,m)&&s.read_manifest(l,B,m));assert(s.read_manifest(l,D,m));std::vector<char> dst(c.size());assert(s.read_object(l,m.refs[0],dst.data(),dst.size())&&dst==c);}
    // Exit without destructors after a committed write; recovery retains complete refs.
    pid_t p=fork();assert(p>=0);if(!p){Store s(dir,1<<20);auto r=s.commit(A,{'5'},one);_exit(r.committed?0:1);}int st;assert(waitpid(p,&st,0)==p&&WIFEXITED(st)&&WEXITSTATUS(st)==0);
    {Store s(dir,1<<20);auto l=s.lease();Manifest m;assert(s.read_manifest(l,A,m));assert(s.read_object(l,m.refs[0],out.data(),out.size()));}
    std::filesystem::remove_all(dir);puts("kv_disk_v2_unit: ok");
}
