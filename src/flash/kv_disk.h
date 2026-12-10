#pragma once
// Flash-Next disk cache (--disk-cache): the file format and the background writer.
// One file per conversation under the host-RAM archive: its KV segments and recurrent states.
// V2 is the original atomic full-file snapshot. V3 appends changed blobs and publishes a new manifest
// through alternating checksummed commit records; previous committed data remains untouched.
//
// A file serves only the engine that wrote it, or one equal in everything that shapes its bytes (the fingerprint: build,
// weights, layout, see FE::dk_fingerprint), and a damaged file is refused, never restored:
//   header (magic, length, fingerprint, tokens, one entry per blob with its size and hash per card), hash of the header, data.
// Written to <path>.part, synced, then renamed: a crash leaves a .part (removed at the next start) or a whole file.
//
// Header only and no GPU types, so that tests/kv_disk_unit.cpp runs all of this without a card.
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <map>
#include <set>
#include <dirent.h>
#include <tuple>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace kvd {

constexpr char kMagic[8] = {'Q', 'F', 'K', 'V', '0', '0', '0', '2'};
constexpr char kMagic3[8] = {'Q', 'F', 'K', 'V', '0', '0', '0', '3'};
constexpr char kMagic4[8] = {'Q', 'F', 'K', 'V', '0', '0', '0', '4'};
constexpr uint64_t kSlot0 = 4096, kSlot1 = 8192, kDataStart = 12288;
constexpr uint32_t kMaxHeader = 1u << 28;
constexpr size_t kChunk = (size_t)64 << 20;

// four 64-bit lanes, a multiply and a rotate per word (several GB/s on one core): finds torn and flipped data, not an attacker
inline uint64_t hash_bytes(const void* data, size_t n) {
    constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    auto rot = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
    uint64_t h[4] = {P1 + P2, P2, 0, 0 - P1};
    const char* p = (const char*)data;
    size_t i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; k++) {
            uint64_t w;
            memcpy(&w, p + i + 8 * k, 8);
            h[k] = rot(h[k] + w * P2, 31) * P1;
        }
    uint64_t t = (uint64_t)n;
    for (int k = 0; k < 4; k++) t = rot(t ^ h[k], 27) * P1 + P2;
    for (; i < n; i++) t = rot(t ^ (uint64_t)(uint8_t)p[i] * P1, 11) * P2;
    t ^= t >> 29;
    t *= P2;
    return t ^ (t >> 32);
}

// A steering key that means the same after a restart. The engine's key holds the vector's index in the loaded list, which changes
// with QE_STEER_DIR; this holds its name, a hash of what it applies (every layer and mode, sidecar scale and strengths folded in) and
// the request's mode, layers and scale. A vector changed or gone yields no matching id, so its files are never loaded as a match.
inline std::string steer_id(const std::string& name, uint64_t vec_hash, int mode, int lo, int hi, float scale) {
    uint32_t bits;
    memcpy(&bits, &scale, 4);
    char b[96];
    snprintf(b, sizeof b, ":%016llx|%d|%d|%d|%08x", (unsigned long long)vec_hash, mode, lo, hi, bits);
    return name + b;
}

enum BlobKind { KV_SEG = 0, END_STATE = 1, CK_STATE = 2 };
struct BlobMeta {
    int kind = KV_SEG;
    int a = 0, b = 0;       // KV_SEG: positions [a, b). A state: position a, prev_m b
    int pend = 0, st_kind = 0;
    std::vector<uint64_t> size, hash;  // per card
    std::vector<uint64_t> offsets;    // V3: absolute immutable blob offsets, per card
};
struct Meta {
    std::string fp;
    std::string steer;  // the steering it was computed with (steer_id), empty: none. Per file: another vector set keeps the unsteered files
    std::vector<int> toks;
    int kv_n = 0, ng = 0;
    std::vector<BlobMeta> blobs;
    uint64_t data_off = 0, total = 0;  // V2 first blob offset, logical bytes of all blobs
    bool incremental = false;
    bool shared = false; // V4: offset zero identifies a content-addressed external block
    uint64_t generation = 0, file_bytes = 0;  // V3 committed file end; V2 exact file length
};
inline uint64_t data_bytes(const Meta& m) {
    uint64_t t = 0;
    for (auto& b : m.blobs)
        for (uint64_t s : b.size) t += s;
    return t;
}

template <class T>
void put(std::vector<char>& v, const T& x) {
    const char* p = (const char*)&x;
    v.insert(v.end(), p, p + sizeof(T));
}
// the whole header; sets m.data_off, m.total
inline std::vector<char> encode_header(Meta& m) {
    std::vector<char> body;
    put(body, (uint32_t)m.fp.size());
    body.insert(body.end(), m.fp.begin(), m.fp.end());
    put(body, (uint32_t)m.steer.size());
    body.insert(body.end(), m.steer.begin(), m.steer.end());
    put(body, (int32_t)m.toks.size());
    put(body, (int32_t)m.kv_n);
    put(body, (int32_t)m.ng);
    put(body, (uint32_t)m.blobs.size());
    for (auto& b : m.blobs) {
        for (int x : {b.kind, b.a, b.b, b.pend, b.st_kind}) put(body, (int32_t)x);
        for (int r = 0; r < m.ng; r++) {
            put(body, (uint64_t)b.size[r]);
            put(body, (uint64_t)b.hash[r]);
            if (m.incremental) put(body, (uint64_t)b.offsets[r]);
        }
    }
    const char* t = (const char*)m.toks.data();
    body.insert(body.end(), t, t + m.toks.size() * 4);
    const char* magic = m.shared ? kMagic4 : m.incremental ? kMagic3 : kMagic;
    std::vector<char> out(magic, magic + 8);
    put(out, (uint32_t)body.size());
    out.insert(out.end(), body.begin(), body.end());
    put(out, hash_bytes(body.data(), body.size()));
    m.data_off = m.incremental ? kDataStart : out.size();
    m.total = data_bytes(m);
    if (!m.incremental) m.file_bytes = m.data_off + m.total;
    return out;
}

inline bool read_all(int fd, void* dst, size_t n, uint64_t off) {
    char* d = (char*)dst;
    while (n) {
        const ssize_t r = pread(fd, d, std::min(n, kChunk), (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        d += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return true;
}
inline bool write_all(int fd, const void* src, size_t n, const std::atomic<bool>* cancel = nullptr) {
    const char* s = (const char*)src;
    while (n) {
        if (cancel && cancel->load()) return false;
        const ssize_t w = write(fd, s, std::min(n, kChunk));
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            if (w == 0) errno = ENOSPC;
            return false;
        }
        s += w;
        n -= (size_t)w;
    }
    return true;
}

// Offset writes avoid disturbing a concurrent reader's position, and use the Windows POSIX shim.
inline bool write_at(int fd, const void* src, size_t n, uint64_t off, const std::atomic<bool>* cancel = nullptr) {
    const char* p = (const char*)src;
    while (n) {
        if (cancel && cancel->load()) { errno = ECANCELED; return false; }
        const ssize_t w = pwrite(fd, p, std::min(n, kChunk), (off_t)off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) { if (!w) errno = ENOSPC; return false; }
        p += w; n -= (size_t)w; off += (uint64_t)w;
    }
    return true;
}

// The records are on separate 4 KiB pages. A torn newest record cannot invalidate its predecessor.
struct CommitRecord { uint64_t generation, header, length, end, checksum; };
static_assert(sizeof(CommitRecord) == 40, "KV commit record must be fixed size");
inline uint64_t record_hash(const CommitRecord& c) {
    return hash_bytes(&c, sizeof(c) - sizeof(c.checksum));
}
inline bool read_record(int fd, uint64_t offset, uint64_t size, CommitRecord& c) {
    if (!read_all(fd, &c, sizeof(c), offset) || c.generation == 0 ||
        c.checksum != record_hash(c) || c.header < kDataStart ||
        c.length < 20 || c.length > (uint64_t)kMaxHeader + 20 ||
        c.header > size || c.length > size - c.header ||
        c.end != c.header + c.length) return false;
    return (c.generation & 1) == (offset == kSlot1 ? 1u : 0u);
}

enum Read {
    RD_OK,
    RD_NOT_OURS,  // no magic: not touched
    RD_OTHER,     // a valid file of another engine or configuration (fingerprint): refused, not touched
    RD_BAD,       // truncated or damaged
};
// Decode a legacy header at zero or a V3 manifest at its committed offset.
inline Read decode_header(int fd, uint64_t limit, uint64_t start, bool inc, const std::string& fp,
                          Meta& m, const char** why = nullptr) {
    auto bad = [&](const char* w) { if (why) *why = w; return RD_BAD; };
    if (start > limit || limit - start < 20) return bad("truncated header");
    char mg[8];
    uint32_t len = 0;
    if (!read_all(fd, mg, 8, start)) return bad("invalid manifest magic");
    const bool shared = inc && memcmp(mg, kMagic4, 8) == 0;
    if (!shared && memcmp(mg, inc ? kMagic3 : kMagic, 8) != 0) return bad("invalid manifest magic");
    if (!read_all(fd, &len, 4, start + 8) || len > kMaxHeader || (uint64_t)len + 20 > limit - start)
        return bad("truncated header");
    const uint64_t header_end = start + 20ull + len;
    if (inc && header_end != limit) return bad("manifest length");
    std::vector<char> body(len);
    uint64_t h = 0;
    if (!read_all(fd, body.data(), len, start + 12) || !read_all(fd, &h, 8, start + 12ull + len))
        return bad("cannot read the header");
    if (h != hash_bytes(body.data(), len)) return bad("header checksum");
    size_t off = 0;
    auto get = [&](void* d, size_t n) {
        if (n > len - off) return false;
        if (n) memcpy(d, body.data() + off, n);
        off += n;
        return true;
    };
    m = Meta{};
    m.incremental = inc;
    m.shared = shared;
    uint32_t fl = 0, nb = 0;
    int32_t n = 0, kv = 0, ng = 0;
    if (!get(&fl, 4) || fl > len - off) return bad("header fields");
    m.fp.assign(body.data() + off, fl);
    off += fl;
    if (!fp.empty() && m.fp != fp) return RD_OTHER; // empty fingerprint is reserved for directory GC
    uint32_t sl = 0;
    if (!get(&sl, 4) || sl > len - off) return bad("header fields");
    m.steer.assign(body.data() + off, sl);
    off += sl;
    if (!get(&n, 4) || !get(&kv, 4) || !get(&ng, 4) || !get(&nb, 4)) return bad("header fields");
    if (n <= 0 || kv < 0 || kv > n || ng <= 0 || ng > 64 || nb > 1u << 16) return bad("header fields");
    const uint64_t blob_fields = (uint64_t)nb * (20 + (uint64_t)ng * (inc ? 24 : 16));
    if (blob_fields + (uint64_t)n * 4 != len - off) return bad("header fields");
    m.kv_n = kv;
    m.ng = ng;
    m.blobs.resize(nb);
    uint64_t total = 0;
    for (auto& b : m.blobs) {
        int32_t f[5];
        if (!get(f, sizeof f)) return bad("header fields");
        b.kind = f[0]; b.a = f[1]; b.b = f[2]; b.pend = f[3]; b.st_kind = f[4];
        b.size.resize(ng);
        b.hash.resize(ng);
        if (inc) b.offsets.resize(ng);
        for (int r = 0; r < ng; r++) {
            if (!get(&b.size[r], 8) || !get(&b.hash[r], 8)) return bad("header fields");
            if (b.size[r] > std::numeric_limits<uint64_t>::max() - total) return bad("data size overflow");
            total += b.size[r];
            if (inc) {
                if (!get(&b.offsets[r], 8)) return bad("invalid blob offset");
                if (!(shared && b.offsets[r] == 0) && (b.offsets[r] < kDataStart ||
                    b.offsets[r] > start || b.size[r] > start - b.offsets[r])) return bad("invalid blob offset");
            }
        }
        if (b.kind < KV_SEG || b.kind > CK_STATE || b.a < 0) return bad("header fields");
        if (b.kind == KV_SEG ? b.b <= b.a || b.a >= n : b.a > n) return bad("header fields");
    }
    m.toks.resize(n);
    if (!get(m.toks.data(), (size_t)n * 4) || off != len) return bad("header fields");
    m.data_off = inc ? kDataStart : header_end;
    m.total = total;
    m.file_bytes = limit;
    if (!inc && total != limit - header_end) return bad("truncated data");
    return RD_OK;
}

// V2 files remain readable. V3 tolerates an interrupted append and a torn newest commit record.
inline Read read_header(const std::string& path, const std::string& fp, Meta& m, const char** why = nullptr) {
    auto bad = [&](const char* w) { if (why) *why = w; return RD_BAD; };
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return bad("cannot open");
    struct Close { int fd; ~Close() { close(fd); } } cl{fd};
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return bad("not a regular file");
    const uint64_t size = (uint64_t)st.st_size;
    char mg[8];
    if (size < 8) return RD_NOT_OURS;
    if (!read_all(fd, mg, 8, 0)) return bad("cannot read");
    if (memcmp(mg, kMagic, 8) == 0) return decode_header(fd, size, 0, false, fp, m, why);
    if (memcmp(mg, kMagic3, 8) != 0 && memcmp(mg, kMagic4, 8) != 0) return RD_NOT_OURS;
    const bool shared = memcmp(mg, kMagic4, 8) == 0;
    if (size < kDataStart) return bad("truncated incremental archive");
    CommitRecord slots[2]{};
    const bool a = read_record(fd, kSlot0, size, slots[0]);
    const bool b = read_record(fd, kSlot1, size, slots[1]);
    std::vector<CommitRecord> candidates;
    if (a) candidates.push_back(slots[0]);
    if (b) candidates.push_back(slots[1]);
    std::sort(candidates.begin(), candidates.end(), [](const CommitRecord& x, const CommitRecord& y) {
        return x.generation > y.generation;
    });
    for (const auto& c : candidates) {
        Meta next;
        const Read v = decode_header(fd, c.end, c.header, true, fp, next, why);
        if (v == RD_OTHER) return v;
        if (v == RD_OK && next.shared == shared) {
            next.generation = c.generation;
            m = std::move(next);
            return RD_OK;
        }
    }
    return bad("no valid incremental commit");
}

// offset of blob i, card r
inline uint64_t blob_off(const Meta& m, size_t i, int r) {
    if (m.incremental) return m.blobs[i].offsets[r];
    uint64_t o = m.data_off;
    for (size_t k = 0; k < i; k++)
        for (uint64_t s : m.blobs[k].size) o += s;
    for (int q = 0; q < r; q++) o += m.blobs[i].size[q];
    return o;
}
// one card's bytes of a blob into memory, checked
inline bool read_blob(int fd, const Meta& m, size_t i, int r, void* dst) {
    const uint64_t n = m.blobs[i].size[r];
    return read_all(fd, dst, n, blob_off(m, i, r)) && hash_bytes(dst, n) == m.blobs[i].hash[r];
}

// A job: the conversation's blobs (ptr[blob][card], held until written: the archive never changes a blob once it is filled)
struct Job {
    long long key = 0;           // the conversation: a newer job of the same one replaces this one
    std::string path, old_path;  // old_path: the file this one replaces, for the caller
    Meta m;
    std::vector<std::vector<const char*>> ptr;
    std::vector<std::shared_ptr<const void>> hold;
    bool incremental = false;  // engine enables V3/V4; legacy fixture/reader remains supported
    bool shared = false; // V4 shared block storage, only under exclusive directory lock
    uint64_t reused_bytes = 0, written_bytes = 0;
    uint64_t signature = 0;  // in-memory snapshot identity, not part of the file format
};
struct Done {
    long long key = 0;
    std::string path, old_path;
    Meta m;
    uint64_t reserved = 0;  // what the caller counted for it
    bool ok = false, cancelled = false;
    int err = 0;
    double ms = 0;
    uint64_t reused_bytes = 0, written_bytes = 0;
    uint64_t signature = 0;
};
// The whole write: hashes, <path>.part, sync, rename. A cancel between chunks stops it. false: nothing stays behind
inline bool write_full_file(Job& j, const std::atomic<bool>* cancel, int& err) {
    Meta& m = j.m;
    m.incremental = false;
    m.shared = false;
    for (size_t i = 0; i < m.blobs.size(); i++) {
        m.blobs[i].hash.resize(m.ng);
        for (int r = 0; r < m.ng; r++) {
            if (cancel && cancel->load()) return false;
            m.blobs[i].hash[r] = hash_bytes(j.ptr[i][r], m.blobs[i].size[r]);
        }
    }
    const std::vector<char> h = encode_header(m);
    const std::string tmp = j.path + ".part";
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) { err = errno; return false; }
    bool ok = write_all(fd, h.data(), h.size(), cancel);
    for (size_t i = 0; ok && i < m.blobs.size(); i++)
        for (int r = 0; ok && r < m.ng; r++) ok = write_all(fd, j.ptr[i][r], m.blobs[i].size[r], cancel);
    if (ok) ok = fdatasync(fd) == 0;
    if (!ok) err = errno;
#ifdef POSIX_FADV_DONTNEED
    if (ok) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // no gigabytes of page cache in front of the n-gram table (disk mode)
#endif
    if (close(fd) != 0 && ok) { err = errno; ok = false; }
    if (ok && rename(tmp.c_str(), j.path.c_str()) != 0) { err = errno; ok = false; }
    if (!ok) unlink(tmp.c_str());
    if (ok) j.written_bytes = m.total;
    return ok;
}

// Compare candidate bytes before referencing them in a new manifest. The hash is an index,
// not a proof of equality; a collision or damaged old payload is rewritten from current RAM.
inline bool same_payload(int fd, uint64_t off, const char* p, uint64_t n, std::vector<char>& scratch,
                         const std::atomic<bool>* cancel) {
    while (n) {
        if (cancel && cancel->load()) return false;
        const size_t k = (size_t)std::min<uint64_t>(n, scratch.size());
        if (!read_all(fd, scratch.data(), k, off) || memcmp(scratch.data(), p, k)) return false;
        n -= k; off += k; p += k;
    }
    return true;
}



struct BlockRef {
    uint64_t scope = 0, hash = 0, size = 0;
    bool operator<(const BlockRef& b) const {
        return std::tie(scope, hash, size) < std::tie(b.scope, b.hash, b.size);
    }
    bool operator==(const BlockRef& b) const {
        return scope == b.scope && hash == b.hash && size == b.size;
    }
};

inline uint64_t block_scope(const std::string& fingerprint, const std::string& steering, int card) {
    std::vector<char> key;
    put(key, (uint64_t)fingerprint.size());
    key.insert(key.end(), fingerprint.begin(), fingerprint.end());
    put(key, (uint64_t)steering.size());
    key.insert(key.end(), steering.begin(), steering.end());
    put(key, (int32_t)card);
    return hash_bytes(key.data(), key.size());
}

enum class BlockPut { Stored, Reused, Conflict, Failed, Cancelled };

class SharedBlockStore {
public:
    explicit SharedBlockStore(std::string directory) : dir_(std::move(directory)) {}

    std::string path(const BlockRef& ref) const {
        char name[96];
        snprintf(name, sizeof name, "/%016llx_%016llx_%016llx.qkb",
                 (unsigned long long)ref.scope, (unsigned long long)ref.hash,
                 (unsigned long long)ref.size);
        return dir_ + name;
    }

    // Single directory writer. Conflict means the caller must use inline data, never overwrite
    // a block possibly referenced by another manifest. The directory must already exist.
    BlockPut store(uint64_t scope, const char* data, size_t size, BlockRef& ref,
                   const std::atomic<bool>* cancel = nullptr) {
        if (cancel && cancel->load()) return BlockPut::Cancelled;
        ref = BlockRef{scope, hash_bytes(data, size), (uint64_t)size};
        const std::string target = path(ref);
        const int existing = open(target.c_str(), O_RDONLY | O_CLOEXEC);
        if (existing >= 0) {
            struct stat st;
            std::vector<char> scratch(1 << 20);
            const bool match = fstat(existing, &st) == 0 && S_ISREG(st.st_mode) &&
                st.st_size >= 0 && (uint64_t)st.st_size == ref.size &&
                same_payload(existing, 0, data, size, scratch, cancel);
            close(existing);
            if (cancel && cancel->load()) return BlockPut::Cancelled;
            return match ? BlockPut::Reused : BlockPut::Conflict;
        }
        if (errno != ENOENT) return BlockPut::Failed;
        const std::string tmp = target + ".part";
        const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) return BlockPut::Failed;
        bool ok = write_all(fd, data, size, cancel) && fdatasync(fd) == 0;
        if (close(fd) != 0) ok = false;
        if (cancel && cancel->load()) ok = false;
        if (ok) ok = rename(tmp.c_str(), target.c_str()) == 0;
#ifndef _WIN32
        if (ok) {
            const int parent = open(dir_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (parent < 0) ok = false;
            else { ok = fsync(parent) == 0; close(parent); }
        }
#endif
        if (!ok) {
            unlink(tmp.c_str());
            return cancel && cancel->load() ? BlockPut::Cancelled : BlockPut::Failed;
        }
        return BlockPut::Stored;
    }

    bool read(const BlockRef& ref, uint64_t expected_scope, void* dst, size_t size) const {
        if (ref.scope != expected_scope || ref.size != size) return false;
        const int fd = open(path(ref).c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        struct stat st;
        const bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
            (uint64_t)st.st_size == ref.size && read_all(fd, dst, size, 0) &&
            hash_bytes(dst, size) == ref.hash;
        close(fd);
        return ok;
    }

    // ONLY call while readers/writers are quiescent and after collecting every
    // live manifest's references, including any recoverable prior commit.
    // Explicit candidate set avoids touching unrelated files or unknown formats.
    uint64_t reclaim(const std::set<BlockRef>& candidates, const std::set<BlockRef>& reachable) const {
        uint64_t removed = 0;
        for (const auto& ref : candidates) {
            if (reachable.count(ref)) continue;
            if (unlink(path(ref).c_str()) == 0) removed += ref.size;
        }
        return removed;
    }

private:
    std::string dir_;
};


// The manifest's verified fingerprint/steering/card determine the namespace. No path
// or external reference supplied by the manifest can escape the cache directory.
inline std::string archive_dir(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    return slash == std::string::npos ? "." : path.substr(0, slash);
}
inline BlockRef manifest_block(const Meta& m, size_t i, int r) {
    const auto& b = m.blobs[i];
    return {block_scope(m.fp, m.steer, r), b.hash[r], b.size[r]};
}
// A cache directory is exclusively locked by the engine. Reclaim only with all
// readers/writers quiescent. Inspect BOTH recoverable manifests, including other
// model fingerprints. If a manifest cannot be examined, keep all blocks.
struct SharedScan {
    uint64_t bytes = 0, reclaimed = 0;
    bool complete = true;
};
inline bool shared_refs(const std::string& path, std::set<BlockRef>& live) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct Close { int fd; ~Close() { close(fd); } } cl{fd};
    struct stat st;
    char magic[8];
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8 ||
        !read_all(fd, magic, 8, 0)) return false;
    if (!memcmp(magic, kMagic, 8) || !memcmp(magic, kMagic3, 8)) return true;
    if (memcmp(magic, kMagic4, 8) || (uint64_t)st.st_size < kDataStart) return false;
    bool found = false;
    for (uint64_t offset : {kSlot0, kSlot1}) {
        CommitRecord c{};
        if (!read_record(fd, offset, (uint64_t)st.st_size, c)) continue;
        Meta m;
        if (decode_header(fd, c.end, c.header, true, "", m) != RD_OK || !m.shared) return false;
        found = true;
        for (size_t i = 0; i < m.blobs.size(); ++i)
            for (int r = 0; r < m.ng; ++r)
                if (m.blobs[i].offsets[r] == 0) live.insert(manifest_block(m, i, r));
    }
    return found;
}

inline SharedScan scan_shared_blocks(const std::string& dir, bool reclaim) {
    SharedScan result;
    SharedBlockStore store(dir);
    std::set<BlockRef> live;
    std::map<BlockRef, uint64_t> candidates;
    DIR* d = opendir(dir.c_str());
    if (!d) { result.complete = false; return result; }
    auto ends = [](const std::string& n, const char* suffix) {
        const size_t k = strlen(suffix);
        return n.size() > k && n.compare(n.size() - k, k, suffix) == 0;
    };
    while (dirent* entry = readdir(d)) {
        const std::string n = entry->d_name, path = dir + "/" + n;
        if (reclaim && ends(n, ".qfk") && !shared_refs(path, live)) result.complete = false;
        if (reclaim && ends(n, ".qkb.part")) {
            // Only clean partial files bearing exactly our canonical block name.
            unsigned long long scope = 0, hash = 0, size = 0;
            if (sscanf(n.c_str(), "%16llx_%16llx_%16llx.qkb.part", &scope, &hash, &size) == 3 &&
                store.path({scope, hash, size}) + ".part" == path) unlink(path.c_str());
            continue;
        }
        if (!ends(n, ".qkb")) continue;
        struct stat st;
        if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            result.complete = false;
            continue;
        }
        result.bytes += (uint64_t)st.st_size;
        unsigned long long scope = 0, hash = 0, size = 0;
        if (sscanf(n.c_str(), "%16llx_%16llx_%16llx.qkb", &scope, &hash, &size) == 3) {
            BlockRef ref{scope, hash, size};
            if (store.path(ref) == path) candidates[ref] = (uint64_t)st.st_size;
        }
    }
    closedir(d);
    if (reclaim && result.complete) {
        for (const auto& entry : candidates) {
            if (live.count(entry.first)) continue;
            if (unlink(store.path(entry.first).c_str()) == 0) {
                result.reclaimed += entry.second;
                result.bytes -= entry.second;
            }
        }
    }
    return result;
}

inline bool read_archive_blob(const std::string& path, int fd, const Meta& m, size_t i, int r, void* dst) {
    if (m.shared && m.blobs[i].offsets[r] == 0) {
        const auto ref = manifest_block(m, i, r);
        return SharedBlockStore(archive_dir(path)).read(ref, ref.scope, dst, ref.size);
    }
    return read_blob(fd, m, i, r, dst);
}
using BlobKey = std::tuple<int, int, int, int, int>;
inline BlobKey blob_key(const BlobMeta& b) { return {b.kind, b.a, b.b, b.pend, b.st_kind}; }

// Append only new/changed blobs and a new manifest. The old commit remains recoverable
// until the new data and manifest have been synced and the alternate record is published.
// Periodic atomic full rewrites reclaim obsolete checkpoints/manifests.
inline bool write_incremental_file(Job& j, const std::atomic<bool>* cancel, int& err) {
    Meta& m = j.m;
    m.incremental = true;
    m.shared = j.shared;
    SharedBlockStore store(archive_dir(j.path));
    j.reused_bytes = j.written_bytes = 0;
    Meta old;
    bool append = read_header(j.path, m.fp, old) == RD_OK && old.incremental &&
                  old.steer == m.steer && old.ng == m.ng && old.shared == m.shared &&
                  old.generation < std::numeric_limits<uint64_t>::max();
    size_t common = 0;
    if (append) {
        while (common < old.toks.size() && common < m.toks.size() && old.toks[common] == m.toks[common]) ++common;
        uint64_t logical = data_bytes(m);
        if (m.shared) {
            logical = kDataStart;
            for (const auto& b : old.blobs) for (int r = 0; r < old.ng; ++r)
                if (b.offsets[r]) logical += b.size[r];
        }
        // Bound retained obsolete history. A failed rewrite leaves the prior committed file.
        if (!common || (old.file_bytes > logical && old.file_bytes - logical > std::max<uint64_t>(logical / 2, 64ull << 20)))
            append = false;
    }
    const std::string tmp = j.path + ".part";
    int fd = open((append ? j.path : tmp).c_str(), append ? (O_RDWR | O_CLOEXEC) :
                  (O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC), 0644);
    if (fd < 0) { err = errno; return false; }
    const uint64_t begin = append ? old.file_bytes : kDataStart;
    uint64_t cursor = begin;
    bool ok = true;
    if (append) {
        // Discard any bytes left by a crash before publication; committed blobs are untouched.
        ok = ftruncate(fd, (off_t)begin) == 0;
    } else {
        std::vector<char> super(kDataStart, 0);
        memcpy(super.data(), m.shared ? kMagic4 : kMagic3, 8);
        ok = write_at(fd, super.data(), super.size(), 0, cancel);
    }
    std::multimap<BlobKey, size_t> previous;
    if (append) for (size_t i = 0; i < old.blobs.size(); ++i) previous.emplace(blob_key(old.blobs[i]), i);
    std::vector<char> scratch(1 << 20);
    for (size_t i = 0; ok && i < m.blobs.size(); ++i) {
        auto& b = m.blobs[i];
        b.hash.resize(m.ng);
        b.offsets.resize(m.ng);
        const auto range = previous.equal_range(blob_key(b));
        const bool prefix_ok = (size_t)(b.kind == KV_SEG ? b.b : b.a) <= common;
        for (int r = 0; ok && r < m.ng; ++r) {
            if (cancel && cancel->load()) { errno = ECANCELED; ok = false; break; }
            const uint64_t n = b.size[r];
            const char* p = j.ptr[i][r];
            b.hash[r] = hash_bytes(p, n);
            bool reused = false;
            if (m.shared) {
                BlockRef ref;
                const auto status = store.store(block_scope(m.fp, m.steer, r), p, n, ref, cancel);
                if (status == BlockPut::Cancelled) { errno = ECANCELED; ok = false; break; }
                if (status == BlockPut::Stored || status == BlockPut::Reused) {
                    b.offsets[r] = 0;
                    if (status == BlockPut::Stored) j.written_bytes += n;
                    else j.reused_bytes += n;
                    continue;
                }
                // Corrupt/colliding block or failed external write: use inline storage.
            }
            if (append && prefix_ok) {
                for (auto it = range.first; it != range.second; ++it) {
                    const auto& prior = old.blobs[it->second];
                    if (prior.offsets[r] != 0 && prior.size[r] == n && prior.hash[r] == b.hash[r] &&
                        same_payload(fd, prior.offsets[r], p, n, scratch, cancel)) {
                        b.offsets[r] = prior.offsets[r];
                        j.reused_bytes += n;
                        reused = true;
                        break;
                    }
                }
            }
            if (!reused) {
                b.offsets[r] = cursor;
                ok = write_at(fd, p, n, cursor, cancel);
                if (ok) { cursor += n; j.written_bytes += n; }
            }
        }
    }
    if (ok) {
        const auto h = encode_header(m);
        m.generation = append ? old.generation + 1 : 1;
        m.file_bytes = cursor + h.size();
        CommitRecord rec{m.generation, cursor, h.size(), m.file_bytes, 0};
        rec.checksum = record_hash(rec);
        ok = write_at(fd, h.data(), h.size(), cursor, cancel) && fdatasync(fd) == 0;
        if (ok && cancel && cancel->load()) { errno = ECANCELED; ok = false; }
        if (ok) ok = write_at(fd, &rec, sizeof(rec), (rec.generation & 1) ? kSlot1 : kSlot0) &&
                     fdatasync(fd) == 0;
    }
    if (!ok) {
        err = errno;
        // Even if a partially written new record exists, truncating its manifest makes it invalid.
        if (append) { ftruncate(fd, (off_t)begin); fdatasync(fd); }
    }
    if (close(fd) != 0 && ok) { err = errno; ok = false; }
    if (!append) {
        if (ok && rename(tmp.c_str(), j.path.c_str()) != 0) { err = errno; ok = false; }
        if (!ok) unlink(tmp.c_str());
    }
    return ok;
}

inline bool write_file(Job& j, const std::atomic<bool>* cancel, int& err) {
    return j.incremental ? write_incremental_file(j, cancel, err) : write_full_file(j, cancel, err);
}

// One background thread; the caller's thread pushes jobs and collects results, the writer touches nothing else.
class Writer {
public:
    Writer() : th_([this] { loop(); }) {}
    ~Writer() { stop(); }
    // A job of the same conversation still queued is replaced, one being written is cancelled (it stops within a chunk).
    // cancel_running = false ([disk-eager], a write after every reply): the one being written finishes (at most one in flight
    // and one queued per conversation; a newer job replaces only the queued one)
    void push(Job&& j, uint64_t reserved, bool cancel_running = true) {
        std::lock_guard<std::mutex> l(mu_);
        for (auto it = q_.begin(); it != q_.end();) {
            if (it->j.key == j.key) {
                finish_locked(it->j, it->reserved, false, true, 0, 0);
                it = q_.erase(it);
            } else {
                ++it;
            }
        }
        if (cancel_running && busy_ && cur_key_ == j.key) cancel_ = true;
        q_.push_back(Item{std::move(j), reserved});
        cv_.notify_all();
    }
    size_t queued() const { std::lock_guard<std::mutex> l(mu_); return q_.size() + (busy_ ? 1 : 0); }
    long long running_key() const { std::lock_guard<std::mutex> l(mu_); return busy_ ? cur_key_ : 0; }  // (0: idle; tests)
    // the path being written for conversation `key` (empty: none running for it)
    std::string running_path(long long key) const {
        std::lock_guard<std::mutex> l(mu_);
        return busy_ && cur_key_ == key ? cur_path_ : std::string();
    }
    // Keep a stable file name across eager writes, including queued jobs not yet collected.
    std::string pending_path(long long key) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto it = q_.rbegin(); it != q_.rend(); ++it) if (it->j.key == key) return it->j.path;
        if (busy_ && cur_key_ == key) return cur_path_;
        for (auto it = done_.rbegin(); it != done_.rend(); ++it) if (it->key == key && it->ok) return it->path;
        return {};
    }
    bool protects(const std::string& path, long long except_key = 0) const {
        std::lock_guard<std::mutex> l(mu_);
        if (busy_ && cur_key_ != except_key && cur_path_ == path) return true;
        for (const auto& it : q_) if (it.j.key != except_key && it.j.path == path) return true;
        for (const auto& it : done_) if (it.ok && it.key != except_key && it.path == path) return true;
        return false;
    }
    // blobs held by queued and running jobs: an eviction of their conversation frees nothing until they are written
    void held(std::vector<const void*>& out) const {
        std::lock_guard<std::mutex> l(mu_);
        for (auto& x : q_)
            for (auto& h : x.j.hold) out.push_back(h.get());
        for (const void* p : cur_hold_) out.push_back(p);
    }
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> l(mu_);
        std::vector<Done> d;
        d.swap(done_);
        return d;
    }
    // until nothing is queued or running; false: the time ran out (a hung disk: the caller goes on)
    bool wait(double seconds) {
        std::unique_lock<std::mutex> l(mu_);
        return cv_.wait_for(l, std::chrono::duration<double>(seconds), [&] { return q_.empty() && !busy_; });
    }
    void stop() {  // the queue is finished first
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    struct Item { Job j; uint64_t reserved; };
    void finish_locked(Job& j, uint64_t reserved, bool ok, bool cancelled, int err, double ms) {
        Done d;
        d.key = j.key;
        d.signature = j.signature;
        d.path = std::move(j.path);
        d.old_path = std::move(j.old_path);
        d.m = std::move(j.m);
        d.reserved = reserved;
        d.ok = ok;
        d.cancelled = cancelled;
        d.err = err;
        d.ms = ms;
        d.reused_bytes = j.reused_bytes;
        d.written_bytes = j.written_bytes;
        done_.push_back(std::move(d));
    }
    void loop() {
        std::unique_lock<std::mutex> l(mu_);
        while (true) {
            cv_.wait(l, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;
            Item it = std::move(q_.front());
            q_.pop_front();
            busy_ = true;
            cancel_ = false;
            cur_key_ = it.j.key;
            cur_path_ = it.j.path;
            cur_hold_.clear();
            for (auto& h : it.j.hold) cur_hold_.push_back(h.get());
            l.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            int err = 0;
            const bool ok = write_file(it.j, &cancel_, err);
            it.j.hold.clear();  // (the blobs of an evicted conversation go back to the archive's memory here)
            it.j.ptr.clear();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            l.lock();
            finish_locked(it.j, it.reserved, ok, !ok && cancel_.load(), err, ms);
            busy_ = false;
            cur_hold_.clear();
            cv_.notify_all();
        }
    }
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> q_;
    std::vector<Done> done_;
    std::vector<const void*> cur_hold_;
    long long cur_key_ = 0;
    std::string cur_path_;
    bool busy_ = false, stop_ = false;
    std::atomic<bool> cancel_{false};
    std::thread th_;
};

}  // namespace kvd
