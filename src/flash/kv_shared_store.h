#pragma once
// Content-addressed immutable KV payloads. Storage only: the manifest owner must
// hold the cache-directory writer lock, account for physical bytes, and coordinate GC.
// A checksum match alone never authorizes reuse: the existing bytes must compare equal.
#include "kv_disk.h"
#include <set>

namespace kvd {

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

} // namespace kvd
