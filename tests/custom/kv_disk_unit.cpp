// CPU test of the Flash-Next disk cache file format and writer (src/flash/kv_disk.h): round trip, every refusal, write failures,
// replaced and cancelled jobs. No GPU. A file that fails any of these must never reach a restore.
#include "flash/kv_disk.h"
#include "flash/kv_shared_store.h"

#ifdef _WIN32
// The production shim maps POSIX rename(path, path); the STL also declares a three-argument overload.
#pragma push_macro("rename")
#undef rename
#endif
#include <filesystem>
#ifdef _WIN32
#pragma pop_macro("rename")
#endif
#ifndef _WIN32
#include <signal.h>
#include <sys/resource.h>
#endif
#include <stdio.h>
#include <stdlib.h>

using namespace kvd;
namespace fs = std::filesystem;
static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static Job make_job(const std::string& path, const std::vector<std::vector<char>>& data, long long key = 1) {
    Job j;
    j.key = key;
    j.path = path;
    j.m.fp = "fp-a";
    j.m.toks = {1, 2, 3, 4, 5, 1 << 30};
    j.m.kv_n = 6;
    j.m.ng = 2;
    BlobMeta s; s.kind = KV_SEG; s.a = 0; s.b = 6; s.size = {data[0].size(), data[1].size()};
    BlobMeta e; e.kind = END_STATE; e.a = 6; e.b = 3; e.pend = 1; e.st_kind = 4; e.size = {data[2].size(), data[3].size()};
    j.m.blobs = {s, e};
    j.ptr = {{data[0].data(), data[1].data()}, {data[2].data(), data[3].data()}};
    return j;
}
static std::vector<char> bytes(size_t n, unsigned seed) {
    std::vector<char> v(n);
    unsigned x = seed;
    for (auto& c : v) { x = x * 1103515245u + 12345u; c = (char)(x >> 16); }
    return v;
}
static void patch(const std::string& p, long off, char xr) {
    FILE* f = fopen(p.c_str(), "r+b");
    fseek(f, off, SEEK_SET);
    int c = fgetc(f);
    fseek(f, off, SEEK_SET);
    fputc(c ^ xr, f);
    fclose(f);
}
static bool exists(const std::string& p) { struct stat s; return stat(p.c_str(), &s) == 0; }

int main() {
    const char* base = getenv("KV_DISK_TEST_DIR");
    const auto root = base ? fs::path(base) : fs::temp_directory_path();
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string dir = (root / ("kv_disk_" + std::to_string(getpid()) + "_" + std::to_string(nonce))).string();
    if (!fs::create_directory(dir)) return 1;
    std::vector<std::vector<char>> d = {bytes(1 << 20, 1), bytes((1 << 20) + 7, 2), bytes(4097, 3), bytes(33, 4)};
    const std::string p = dir + "/a.qfk";

    {   // round trip
        Job j = make_job(p, d);
        int err = 0;
        EXPECT(write_file(j, nullptr, err));
        EXPECT(exists(p) && !exists(p + ".part"));
        Meta m;
        EXPECT(read_header(p, "fp-a", m) == RD_OK);
        EXPECT(m.toks == j.m.toks && m.kv_n == 6 && m.ng == 2 && m.blobs.size() == 2);
        EXPECT(m.blobs[1].kind == END_STATE && m.blobs[1].a == 6 && m.blobs[1].b == 3 && m.blobs[1].pend == 1 && m.blobs[1].st_kind == 4);
        const int fd = open(p.c_str(), O_RDONLY);
        for (size_t i = 0; i < 2; i++)
            for (int r = 0; r < 2; r++) {
                std::vector<char> got(m.blobs[i].size[r]);
                EXPECT(read_blob(fd, m, i, r, got.data()));
                EXPECT(got == d[i * 2 + r]);
            }
        close(fd);
        // another configuration: refused without reading on
        Meta o;
        EXPECT(read_header(p, "fp-b", o) == RD_OTHER);
    }
    {   // the steering of a file: kept apart from the fingerprint, round trip; a flipped byte in it is a damaged file; every part of the id counts
        const std::string q = dir + "/s.qfk";
        const std::string id = steer_id("strata_l8_33", 0x1234, 1, 8, 33, 1.f);
        Job j = make_job(q, d);
        j.m.steer = id;
        int err = 0;
        EXPECT(write_file(j, nullptr, err));
        Meta m;
        EXPECT(read_header(q, "fp-a", m) == RD_OK && m.steer == id && m.toks == j.m.toks);
        Meta o;
        EXPECT(read_header(q, "fp-b", o) == RD_OTHER);
        Meta none;
        EXPECT(read_header(p, "fp-a", none) == RD_OK && none.steer.empty());  // (unsteered)
        const size_t at = 12 + 4 + j.m.fp.size() + 4 + 3;  // a byte of the id
        patch(q, (long)at, 1);
        Meta bad;
        EXPECT(read_header(q, "fp-a", bad) == RD_BAD);
        unlink(q.c_str());
        EXPECT(steer_id("a", 1, 1, 8, 33, 1.f) == steer_id("a", 1, 1, 8, 33, 1.f));
        for (const std::string& x : {steer_id("b", 1, 1, 8, 33, 1.f), steer_id("a", 2, 1, 8, 33, 1.f), steer_id("a", 1, 0, 8, 33, 1.f),
                                     steer_id("a", 1, 1, 9, 33, 1.f), steer_id("a", 1, 1, 8, 32, 1.f), steer_id("a", 1, 1, 8, 33, 0.5f)})
            EXPECT(x != steer_id("a", 1, 1, 8, 33, 1.f));
    }
    const off_t full = [&] { struct stat s; stat(p.c_str(), &s); return s.st_size; }();
    {   // truncated anywhere: refused, also in the header and at the last byte
        const std::string q = dir + "/t.qfk";
        for (off_t cut : {(off_t)0, (off_t)7, (off_t)8, (off_t)11, (off_t)40, (off_t)200, full / 2, full - 1}) {
            fs::copy_file(p, q, fs::copy_options::overwrite_existing);
            fs::resize_file(q, cut);
            Meta m;
            const Read v = read_header(q, "fp-a", m);
            EXPECT(cut < 8 ? v == RD_NOT_OURS : v == RD_BAD);
        }
        // a longer file too
        fs::copy_file(p, q, fs::copy_options::overwrite_existing);
        fs::resize_file(q, full + 1);
        Meta m;
        EXPECT(read_header(q, "fp-a", m) == RD_BAD);
        // not our magic
        patch(q, 0, 1);
        Meta m2;
        EXPECT(read_header(q, "fp-a", m2) == RD_NOT_OURS);
        unlink(q.c_str());
    }
    {   // a flipped bit in the header: refused; in the data: the header passes, the read of that blob fails
        const std::string q = dir + "/f.qfk";
        Meta m0;
        read_header(p, "fp-a", m0);
        for (long off : {12L, 20L, (long)m0.data_off - 30, (long)m0.data_off - 1}) {
            fs::copy_file(p, q, fs::copy_options::overwrite_existing);
            patch(q, off, 4);
            Meta m;
            EXPECT(read_header(q, "fp-a", m) == RD_BAD);
        }
        fs::copy_file(p, q, fs::copy_options::overwrite_existing);
        patch(q, full - 1, 1);
        Meta m;
        EXPECT(read_header(q, "fp-a", m) == RD_OK);
        const int fd = open(q.c_str(), O_RDONLY);
        std::vector<char> a(m.blobs[0].size[0]), z(m.blobs[1].size[1]);
        EXPECT(read_blob(fd, m, 0, 0, a.data()));   // the other blobs still read
        EXPECT(!read_blob(fd, m, 1, 1, z.data()));  // the damaged one does not
        close(fd);
        unlink(q.c_str());
    }
    {   // disk full on a real descriptor; a file size limit mid-write: failure, no file and no .part left
#ifndef _WIN32
        const int fd = open("/dev/full", O_WRONLY);
        if (fd >= 0) {
            errno = 0;
            EXPECT(!write_all(fd, d[0].data(), d[0].size()));
            EXPECT(errno == ENOSPC);
            close(fd);
        }
        signal(SIGXFSZ, SIG_IGN);
        rlimit old, lim;
        getrlimit(RLIMIT_FSIZE, &old);
        lim = old;
        lim.rlim_cur = 1 << 16;
        setrlimit(RLIMIT_FSIZE, &lim);
        const std::string q = dir + "/full.qfk";
        Job j = make_job(q, d);
        int err = 0;
        EXPECT(!write_file(j, nullptr, err));
        EXPECT(err != 0 && !exists(q) && !exists(q + ".part"));
        setrlimit(RLIMIT_FSIZE, &old);
#endif
        // an unwritable place
        Job j2 = make_job(dir + "/no/such/dir/x.qfk", d);
        int missing_err = 0;
        EXPECT(!write_file(j2, nullptr, missing_err) && missing_err == ENOENT);
    }
    {   // the writer: a queued job of the same conversation is replaced, the result says so; the held blobs are listed
        // (a big first job keeps the writer busy while the others are pushed)
        std::vector<std::vector<char>> big = {bytes(64 << 20, 5), bytes(64 << 20, 6), bytes(16, 7), bytes(16, 8)};
        Writer w;
        Job first = make_job(dir + "/w0.qfk", big, 7);
        first.signature = 1007;
        auto keep = std::make_shared<int>(1);
        first.hold.push_back(keep);
        w.push(std::move(first), 10);
        Job second = make_job(dir + "/w1.qfk", d, 8);
        Job third = make_job(dir + "/w2.qfk", d, 8);
        second.signature = 2008;
        third.signature = 3008;
        w.push(std::move(second), 20);
        w.push(std::move(third), 30);
        std::vector<const void*> held;
        w.held(held);
        EXPECT(w.wait(60));
        std::vector<Done> dn = w.take_done();
        EXPECT(dn.size() == 3);
        uint64_t res = 0;
        int ok = 0, canc = 0;
        for (auto& x : dn) {
            res += x.reserved; ok += x.ok; canc += x.cancelled;
            EXPECT(x.signature == (x.reserved == 10 ? 1007u : x.reserved == 20 ? 2008u : 3008u));
        }
        EXPECT(res == 60 && ok == 2 && canc == 1);
        EXPECT(exists(dir + "/w0.qfk") && exists(dir + "/w2.qfk") && !exists(dir + "/w1.qfk"));
        EXPECT(keep.use_count() == 1);  // the writer let go of the blobs
        // cancelled while running: nothing stays
        Job a = make_job(dir + "/c0.qfk", big, 9);
        Job b = make_job(dir + "/c1.qfk", d, 9);
        w.push(std::move(a), 1);
        w.push(std::move(b), 2);
        EXPECT(w.wait(60));
        EXPECT(!exists(dir + "/c0.qfk.part") && exists(dir + "/c1.qfk"));
        // [disk-eager] cancel_running = false: the running write of the conversation finishes, a newer queued one
        // replaces only the queued one (one in flight, one queued per conversation)
        w.take_done();
        Job e0 = make_job(dir + "/e0.qfk", big, 11);
        Job e1 = make_job(dir + "/e1.qfk", d, 11);
        Job e2 = make_job(dir + "/e2.qfk", d, 11);
        w.push(std::move(e0), 1, false);
        for (int i = 0; i < 100000 && w.running_key() != 11; i++) usleep(10);
        EXPECT(w.running_key() == 11);
        EXPECT(w.running_path(11) == dir + "/e0.qfk" && w.running_path(12).empty());
        w.push(std::move(e1), 2, false);
        w.push(std::move(e2), 3, false);
        EXPECT(w.wait(60));
        dn = w.take_done();
        ok = canc = 0;
        for (auto& x : dn) { ok += x.ok; canc += x.cancelled; }
        EXPECT(dn.size() == 3 && ok == 2 && canc == 1);
        EXPECT(exists(dir + "/e0.qfk") && !exists(dir + "/e1.qfk") && exists(dir + "/e2.qfk"));
        // a failed job reports its error
        w.take_done();
        w.push(make_job(dir + "/no/such/x.qfk", d, 10), 1);
        EXPECT(w.wait(60));
        dn = w.take_done();
        EXPECT(dn.size() == 1 && !dn[0].ok && !dn[0].cancelled && dn[0].err == ENOENT);
        w.stop();
    }
    {   // V3: exact reuse, changed payload, interrupted append, torn newest commit, and migration.
        const std::string q = dir + "/incremental.qfk";
        Job first = make_job(q, d);
        first.incremental = true;
        int err = 0;
        EXPECT(write_file(first, nullptr, err));
        EXPECT(first.written_bytes == data_bytes(first.m) && first.reused_bytes == 0);
        Meta initial;
        EXPECT(read_header(q, "fp-a", initial) == RD_OK && initial.incremental && initial.generation == 1);
        auto changed = d;
        changed[2][0] ^= 1;
        Job second = make_job(q, changed);
        second.incremental = true;
        EXPECT(write_file(second, nullptr, err));
        EXPECT(second.reused_bytes == d[0].size() + d[1].size() + d[3].size());
        EXPECT(second.written_bytes == d[2].size());
        Meta current;
        EXPECT(read_header(q, "fp-a", current) == RD_OK && current.generation == 2);
        EXPECT(blob_off(current, 0, 0) == blob_off(initial, 0, 0));
        EXPECT(blob_off(current, 1, 0) != blob_off(initial, 1, 0));
        int fd = open(q.c_str(), O_RDONLY);
        std::vector<char> got(changed[2].size());
        EXPECT(read_blob(fd, current, 1, 0, got.data()) && got == changed[2]);
        close(fd);
        // Unpublished trailing data is ignored on restart.
        fd = open(q.c_str(), O_WRONLY | O_APPEND);
        EXPECT(write_all(fd, "interrupted", 11));
        close(fd);
        Meta recovered;
        EXPECT(read_header(q, "fp-a", recovered) == RD_OK && recovered.generation == 2);
        // A torn latest commit falls back to the previous immutable manifest.
        patch(q, (long)kSlot0, 1);
        EXPECT(read_header(q, "fp-a", recovered) == RD_OK && recovered.generation == 1);
        fd = open(q.c_str(), O_RDONLY);
        EXPECT(read_blob(fd, recovered, 1, 0, got.data()) && got == d[2]);
        close(fd);
        Job third = make_job(q, changed);
        third.incremental = true;
        EXPECT(write_file(third, nullptr, err));
        EXPECT(read_header(q, "fp-a", recovered) == RD_OK && recovered.generation == 2);
        // A damaged old payload must not be reused even if its manifest hash matches.
        patch(q, (long)blob_off(recovered, 0, 0), 1);
        Job repair = make_job(q, changed);
        repair.incremental = true;
        EXPECT(write_file(repair, nullptr, err));
        EXPECT(repair.written_bytes == d[0].size());
        EXPECT(read_header(q, "fp-a", recovered) == RD_OK && recovered.generation == 3);
        fd = open(q.c_str(), O_RDONLY);
        std::vector<char> kv(d[0].size());
        EXPECT(read_blob(fd, recovered, 0, 0, kv.data()) && kv == d[0]);
        close(fd);
        std::atomic<bool> cancel{true};
        Job cancelled = make_job(q, d);
        cancelled.incremental = true;
        EXPECT(!write_file(cancelled, &cancel, err));
        EXPECT(read_header(q, "fp-a", recovered) == RD_OK && recovered.generation == 3);
        EXPECT(!exists(q + ".part"));
        Meta other;
        EXPECT(read_header(q, "fp-b", other) == RD_OTHER);
        const std::string legacy = dir + "/migration.qfk";
        Job old = make_job(legacy, d);
        EXPECT(write_file(old, nullptr, err));
        Job upgraded = make_job(legacy, d);
        upgraded.incremental = true;
        EXPECT(write_file(upgraded, nullptr, err));
        EXPECT(read_header(legacy, "fp-a", recovered) == RD_OK && recovered.incremental && recovered.generation == 1);
    }
    {   // Two separate conversations can reference the same immutable block.
        SharedBlockStore store(dir);
        const auto scope = block_scope("fp-a", "", 0);
        const auto other_scope = block_scope("fp-a", "", 1);
        BlockRef a, b, c, different;
        EXPECT(store.store(scope, d[0].data(), d[0].size(), a) == BlockPut::Stored);
        EXPECT(store.store(scope, d[0].data(), d[0].size(), b) == BlockPut::Reused);
        EXPECT(a == b && store.path(a) == store.path(b));
        EXPECT(store.store(other_scope, d[0].data(), d[0].size(), c) == BlockPut::Stored);
        EXPECT(!(a == c));
        std::vector<char> got(d[0].size());
        EXPECT(store.read(a, scope, got.data(), got.size()) && got == d[0]);
        EXPECT(!store.read(a, other_scope, got.data(), got.size()));
        EXPECT(!store.read(a, scope, got.data(), got.size() - 1));
        auto changed = d[0];
        changed[0] ^= 1;
        EXPECT(store.store(scope, changed.data(), changed.size(), different) == BlockPut::Stored);
        EXPECT(!(a == different));
        // A corrupted immutable file must not be overwritten under an existing reference.
        patch(store.path(a), 0, 1);
        EXPECT(!store.read(a, scope, got.data(), got.size()));
        EXPECT(store.store(scope, d[0].data(), d[0].size(), b) == BlockPut::Conflict);
        // Reopen the store: references do not depend on in-process state.
        SharedBlockStore reopened(dir);
        EXPECT(reopened.read(different, scope, got.data(), got.size()) && got == changed);
        std::atomic<bool> stop{true};
        BlockRef ignored;
        EXPECT(store.store(scope, d[1].data(), d[1].size(), ignored, &stop) == BlockPut::Cancelled);
        // Shared references remain reachable until every owning manifest is removed.
        std::set<BlockRef> candidates{a, c, different};
        EXPECT(store.reclaim(candidates, {a, different}) == c.size);
        EXPECT(exists(store.path(a)) && exists(store.path(different)) && !exists(store.path(c)));
        EXPECT(store.reclaim(candidates, {}) == a.size + different.size);
    }
    {   // Integrated V4: two independent manifests share physical blocks, including after restart.
        const std::string vdir = dir + "/v4";
        EXPECT(mkdir(vdir.c_str(), 0700) == 0);
        const std::string a = vdir + "/agent-a.qfk", b = vdir + "/agent-b.qfk";
        Job one = make_job(a, d);
        one.incremental = one.shared = true;
        int err = 0;
        EXPECT(write_file(one, nullptr, err));
        EXPECT(one.written_bytes == data_bytes(one.m));
        auto branch = d;
        branch[2][0] ^= 3;
        Job two = make_job(b, branch, 2);
        two.incremental = two.shared = true;
        EXPECT(write_file(two, nullptr, err));
        EXPECT(two.reused_bytes == d[0].size() + d[1].size() + d[3].size());
        EXPECT(two.written_bytes == d[2].size());
        Meta ma, mb;
        EXPECT(read_header(a, "fp-a", ma) == RD_OK && ma.shared);
        EXPECT(read_header(b, "fp-a", mb) == RD_OK && mb.shared);
        EXPECT(manifest_block(ma, 0, 0) == manifest_block(mb, 0, 0));
        int fd = open(b.c_str(), O_RDONLY);
        std::vector<char> got(d[0].size());
        EXPECT(read_archive_blob(b, fd, mb, 0, 0, got.data()) && got == d[0]);
        close(fd);
        auto scan = scan_shared_blocks(vdir, true);
        EXPECT(scan.complete && scan.bytes == data_bytes(one.m) + d[2].size() && scan.reclaimed == 0);
        // An old generation still protects its block even after the latest manifest changes.
        Job next = make_job(b, d, 2);
        next.incremental = next.shared = true;
        EXPECT(write_file(next, nullptr, err));
        EXPECT(unlink(a.c_str()) == 0);
        scan = scan_shared_blocks(vdir, true);
        EXPECT(scan.complete && scan.reclaimed == 0);
        patch(b, (long)kSlot0, 1); // recover generation 1, whose unique state must still exist
        EXPECT(read_header(b, "fp-a", mb) == RD_OK && mb.generation == 1);
        fd = open(b.c_str(), O_RDONLY);
        got.resize(branch[2].size());
        EXPECT(read_archive_blob(b, fd, mb, 1, 0, got.data()) && got == branch[2]);
        close(fd);
        EXPECT(unlink(b.c_str()) == 0);
        scan = scan_shared_blocks(vdir, true);
        EXPECT(scan.complete && scan.bytes == 0 && scan.reclaimed == data_bytes(one.m) + d[2].size());
        // A corrupt shared block must cause a cache miss or an inline fallback, never a false hit.
        Job c = make_job(a, d);
        c.incremental = c.shared = true;
        EXPECT(write_file(c, nullptr, err));
        EXPECT(read_header(a, "fp-a", ma) == RD_OK);
        SharedBlockStore store(vdir);
        patch(store.path(manifest_block(ma, 0, 0)), 0, 1);
        Job repair = make_job(b, d, 2);
        repair.incremental = repair.shared = true;
        EXPECT(write_file(repair, nullptr, err));
        EXPECT(read_header(b, "fp-a", mb) == RD_OK && mb.blobs[0].offsets[0] != 0);
        fd = open(b.c_str(), O_RDONLY);
        got.resize(d[0].size());
        EXPECT(read_archive_blob(b, fd, mb, 0, 0, got.data()) && got == d[0]);
        close(fd);
    }
    EXPECT(fs::remove_all(dir) > 0);
    printf(fails ? "kv_disk_unit: %d FAILED\n" : "kv_disk_unit: ok\n", fails);
    return fails ? 1 : 0;
}
