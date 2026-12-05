#pragma once
// Opt-in disk CAS for immutable archive blobs. Manifests retain the exact
// existing token/fingerprint/steering/state metadata; storage dedup does not
// grant permission to reuse a KV state in another context. One writer under
// the engine's directory flock; readers lease manifests while reading.
#include "kv_disk.h"
#include "kv_cache_policy.h"
#include <dirent.h>
#include <sys/statvfs.h>
#include <map>
#include <set>
#include <utility>
#include <ctime>

namespace kvd {

inline std::string blob_name(uint64_t hash, uint64_t size) {
    char name[40];
    snprintf(name, sizeof name, "%016llx_%016llx.qkb", (unsigned long long)hash, (unsigned long long)size);
    return name;
}
inline bool blob_filename(const std::string& s) {
    if (s.size() != 37 || s[16] != '_' || s.substr(33) != ".qkb") return false;
    for (size_t i = 0; i < 33; ++i)
        if (i != 16 && !((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f'))) return false;
    return true;
}
inline bool ends_with(const std::string& s, const char* end) {
    const size_t n = strlen(end);
    return s.size() > n && s.compare(s.size() - n, n, end) == 0;
}
inline bool regular_size(const std::string& path, uint64_t size) {
    struct stat st;
    return lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size == size;
}
inline bool sync_dir(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    bool ok = fsync(fd) == 0;
    int err = errno;
    close(fd);
    errno = err;
    return ok;
}
inline bool remove_file(const std::string& path) { return unlink(path.c_str()) == 0 || errno == ENOENT; }

// Publish fully written immutable data. The caller syncs the parent directory
// before publishing a manifest that refers to these files.
inline bool publish_bytes(const std::string& path, const char* data, size_t size,
                          const std::atomic<bool>* cancel, int& err) {
    const std::string part = path + ".part";
    int fd = open(part.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) { err = errno; return false; }
    bool ok = write_all(fd, data, size, cancel);
    if (ok) ok = fdatasync(fd) == 0;
    if (!ok) err = cancel && cancel->load() ? ECANCELED : (errno ? errno : EIO);
#ifdef POSIX_FADV_DONTNEED
    if (ok) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    if (close(fd) != 0 && ok) { err = errno; ok = false; }
    if (ok && cancel && cancel->load()) { err = ECANCELED; ok = false; }
    if (ok && rename(part.c_str(), path.c_str()) != 0) { err = errno; ok = false; }
    if (!ok) unlink(part.c_str());
    return ok;
}

class DedupStore {
    struct Object { uint64_t bytes = 0; size_t refs = 0; };
    struct Entry {
        uint64_t header = 0, logical = 0, identity = 0;
        bool external = false;
        uint64_t used = 0, heat_at = 0, persisted_at = 0;
        double heat = 0.;
        int reusable_tokens = 0;
        bool compatible = true;
        size_t readers = 0;
        std::set<std::string> objects;
    };
    struct Input { uint64_t size; const char* data; };
    using Entries = std::map<std::string, Entry>;
    std::string root_, objects_dir_, writing_;
    uint64_t budget_, reserve_, used_ = 0, reserved_ = 0;
    const bool smart_;
    const std::string active_fp_;
    uint64_t evictions_ = 0, reclaimed_ = 0, refusals_ = 0, touches_ = 0;
    mutable std::mutex mu_;
    std::mutex writer_mu_;
    Entries entries_;
    std::map<std::string, Object> objects_;

    std::string object_path(const std::string& key) const { return objects_dir_ + "/" + key; }
    bool manifest_path(const std::string& path) const {
        const std::string prefix = root_ + "/";
        return path.compare(0, prefix.size(), prefix) == 0 &&
            path.find('/', prefix.size()) == std::string::npos && ends_with(path, ".qfk");
    }
    static uint64_t wall_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    static bool matches_entry(const Entry& e, const Meta& m) {
        return e.external == m.external && e.identity == m.header_hash;
    }
    void release_ref(const std::string& key) {
        auto it = objects_.find(key);
        if (it == objects_.end() || !it->second.refs) return;
        if (--it->second.refs == 0 && remove_file(object_path(key))) {
            used_ -= it->second.bytes;
            objects_.erase(it);
        }
        // A failed unlink stays charged (refs=0), never treated as free space.
    }
    bool erase_entry(Entries::iterator it, bool unlink_manifest) {
        if (it->second.readers) return false;
        if (unlink_manifest && !remove_file(it->first)) return false;
        used_ -= it->second.header;
        for (const auto& key : it->second.objects) release_ref(key);
        entries_.erase(it);
        return true;
    }
    bool victim_allowed(const Entries::value_type& e, const std::string& old) const {
        return !e.second.readers && e.first != writing_ && e.first != old;
    }
    uint64_t freeable(const std::string& old) const {
        std::map<std::string, size_t> refs;
        for (const auto& [k, o] : objects_) refs[k] = o.refs;
        uint64_t n = 0;
        for (const auto& e : entries_) if (victim_allowed(e, old)) {
            n += e.second.header;
            for (const auto& k : e.second.objects)
                if (--refs.at(k) == 0) n += objects_.at(k).bytes;
        }
        return n;
    }
    void describe(Entry& en, const Meta& m) const {
        en.compatible = active_fp_.empty() || m.fp == active_fp_;
        for (const auto& b : m.blobs)
            if (b.kind != KV_SEG && b.a > 0 && b.a <= m.kv_n)
                en.reusable_tokens = std::max(en.reusable_tokens, b.a);
        en.persisted_at = en.heat_at = en.used;
    }
    uint64_t marginal_bytes(const Entry& en) const {
        uint64_t n = en.header;
        for (const auto& key : en.objects) {
            const auto& object = objects_.at(key);
            if (object.refs == 1) n += object.bytes;
        }
        return n;
    }
    double retention(const Entry& en, uint64_t now) const {
        return kvpolicy::value(en.compatible, en.reusable_tokens, marginal_bytes(en),
                               en.used, en.heat, en.heat_at, now);
    }
    uint64_t free_disk() const {
        struct statvfs v;
        if (statvfs(root_.c_str(), &v) != 0) return 0;
        return (uint64_t)v.f_bavail * v.f_frsize;
    }
    bool room(uint64_t need, const std::string& old = "") {
        if (need > budget_) return false;
        const auto deficit = [](uint64_t a, uint64_t b) { return a > b ? a-b : 0; };
        const uint64_t free = free_disk();
        const uint64_t disk_need = need > UINT64_MAX-reserve_ ? UINT64_MAX : need+reserve_;
        const uint64_t required = std::max(deficit(used_, budget_-need), deficit(disk_need, free));
        if (required && required > freeable(old)) return false;
        while (used_ > budget_-need || free_disk() < disk_need) {
            auto victim = entries_.end();
            double lowest = 0.;
            const auto now = wall_ns();
            // Re-evaluate marginal reclaim after each deletion: a shared
            // object is freeable only when its last reference goes away.
            for (auto it = entries_.begin(); it != entries_.end(); ++it) {
                if (!victim_allowed(*it, old)) continue;
                const double score = smart_ ? retention(it->second, now) : 0.;
                if (victim == entries_.end() || score < lowest ||
                    (score == lowest && it->second.used < victim->second.used)) {
                    victim = it; lowest = score;
                }
            }
            const auto before = used_;
            if (victim == entries_.end() || !erase_entry(victim, true)) return false;
            ++evictions_;
            reclaimed_ += before-used_;
        }
        return true;
    }
    // A hash match is only a lookup hint: compare every byte before sharing
    // an existing object (also catches same-size corruption). No collision
    // can cause a different payload to be substituted at write time.
    bool identical(const std::string& path, const Input& in, const std::atomic<bool>* cancel) const {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) return false;
        struct Close { int fd; ~Close() { close(fd); } } cl{fd};
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || (uint64_t)st.st_size != in.size) return false;
        std::vector<char> buf((size_t)std::min<uint64_t>(in.size, 1 << 20));
        for (uint64_t at = 0; at < in.size;) {
            if (cancel && cancel->load()) return false;
            size_t n = (size_t)std::min<uint64_t>(buf.size(), in.size-at);
            if (!read_all(fd, buf.data(), n, at) || memcmp(buf.data(), in.data+at, n)) return false;
            at += n;
        }
        return true;
    }
    // Scan every compatible or incompatible fingerprint, so a model/build
    // change cannot silently escape the one disk budget. v2 flat files count
    // in full; v3 manifests count once plus the unique referenced objects.
    bool recover_entry(const std::string& path) {
        Meta m;
        const char* why = "";
        const Read rd = read_header(path, "", m, &why, true, true);
        if (rd == RD_NOT_OURS) return true;
        if (rd != RD_OK) {
            // A transient I/O failure is not evidence that a manifest is
            // corrupt. Do not unlink or GC any object on incomplete scans.
            if (!strcmp(why, "cannot open") || !strcmp(why, "cannot read") ||
                !strcmp(why, "cannot read the header")) return false;
            return remove_file(path);
        }
        Entry en;
        en.external = m.external;
        en.identity = m.header_hash;
        en.header = m.data_off + (m.external ? 0 : m.total);
        en.logical = m.data_off + m.total;
        struct stat st;
        if (lstat(path.c_str(), &st) != 0) return false;
        en.used = (uint64_t)st.st_mtim.tv_sec*1000000000ull + st.st_mtim.tv_nsec;
        describe(en, m);
        std::map<std::string, uint64_t> sizes;
        if (m.external) for (const auto& b : m.blobs) for (int r = 0; r < m.ng; ++r) {
            if (!b.size[r]) continue;
            const auto key = blob_name(b.hash[r], b.size[r]);
            if (!regular_size(object_path(key), b.size[r])) return remove_file(path);
            sizes[key] = b.size[r];
            en.objects.insert(key);
        }
        for (const auto& [k, n] : sizes) {
            auto [it, fresh] = objects_.try_emplace(k, Object{n, 0});
            if (fresh) used_ += n;
            ++it->second.refs;
        }
        used_ += en.header;
        entries_.emplace(path, std::move(en));
        return true;
    }

public:
    struct Stats { uint64_t used, reserved, logical, objects, manifests, saved; };
    struct PolicyStats { bool smart; uint64_t evictions, reclaimed, refusals, touches, hot; };
    class Lease {
        friend class DedupStore;
        DedupStore* store_;
        std::string path_;
        Lease(DedupStore* store, const std::string& path) : store_(store), path_(path) {}
    public:
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            std::lock_guard<std::mutex> l(store_->mu_);
            auto it = store_->entries_.find(path_);
            if (it != store_->entries_.end()) --it->second.readers;
        }
    };
    static std::string object_directory(const std::string& root) { return root + "/.qfk-blobs-v1"; }
    DedupStore(std::string root, uint64_t budget, uint64_t reserve, bool smart = false, std::string active_fp = "")
        : root_(std::move(root)), objects_dir_(object_directory(root_)), budget_(budget), reserve_(reserve),
          smart_(smart), active_fp_(std::move(active_fp)) {}
    bool smart_enabled() const { return smart_; }
    // Called once, before requests or the writer thread, under directory flock.
    bool recover() {
        if (mkdir(objects_dir_.c_str(), 0700) != 0 && errno != EEXIST) return false;
        struct stat st;
        if (lstat(objects_dir_.c_str(), &st) || !S_ISDIR(st.st_mode) || !sync_dir(root_)) return false;
        DIR* d = opendir(root_.c_str());
        if (!d) return false;
        bool ok = true;
        for (;;) {
            errno = 0; dirent* de = readdir(d);
            if (!de) { ok &= errno == 0; break; }
            const std::string name = de->d_name, path = root_ + "/" + name;
            if (ends_with(name, ".qfk.part")) ok &= remove_file(path);
            else if (ends_with(name, ".qfk")) ok &= recover_entry(path);
        }
        closedir(d);
        if (!ok) return false; // cannot prove reachability; do not GC
        d = opendir(objects_dir_.c_str());
        if (!d) return false;
        for (;;) {
            errno = 0; dirent* de = readdir(d);
            if (!de) { ok &= errno == 0; break; }
            const std::string name = de->d_name;
            const bool part = ends_with(name, ".part") && blob_filename(name.substr(0, name.size()-5));
            if (part || (blob_filename(name) && !objects_.count(name))) ok &= remove_file(object_path(name));
        }
        closedir(d);
        return ok && room(0);
    }
    bool matches(const std::string& path, const Meta& m) const {
        std::lock_guard<std::mutex> l(mu_);
        auto it = entries_.find(path);
        return it != entries_.end() && matches_entry(it->second, m);
    }
    std::unique_ptr<Lease> pin(const std::string& path, const Meta& m) {
        std::lock_guard<std::mutex> l(mu_);
        auto it = entries_.find(path);
        if (it == entries_.end() || path == writing_ || !matches_entry(it->second, m)) return {};
        auto lease = std::unique_ptr<Lease>(new Lease(this, path));
        ++it->second.readers;
        return lease;
    }
    bool drop(const std::string& path, const Meta* expected = nullptr) {
        std::lock_guard<std::mutex> l(mu_);
        if (path == writing_) return false;
        auto it = entries_.find(path);
        return it == entries_.end() || ((!expected || matches_entry(it->second, *expected)) && erase_entry(it, true));
    }
    void touch(const std::string& path, const Meta& m) {
        std::lock_guard<std::mutex> l(mu_);
        auto it = entries_.find(path);
        if (it != entries_.end() && matches_entry(it->second, m)) {
            Entry& en = it->second;
            const auto now = wall_ns();
            en.used = now;
            ++touches_;
            if (smart_) {
                en.heat = std::min(kvpolicy::max_heat, kvpolicy::decay(en.heat,en.heat_at,now)+1.);
                en.heat_at = now;
                // Persist recency without doing a filesystem write on every
                // RAM prefix hit. Exact heat is intentionally run-local.
                if (now < en.persisted_at || now-en.persisted_at >= 30000000000ULL)
                    if (utimensat(AT_FDCWD, path.c_str(), nullptr, 0) == 0) en.persisted_at = now;
            } else utimensat(AT_FDCWD, path.c_str(), nullptr, 0);
        }
    }
    PolicyStats policy_stats() const {
        std::lock_guard<std::mutex> l(mu_);
        const auto now = wall_ns();
        uint64_t hot = 0;
        for (const auto& [path, en] : entries_)
            if (kvpolicy::decay(en.heat,en.heat_at,now) >= 3.) ++hot;
        return {smart_, evictions_, reclaimed_, refusals_, touches_, hot};
    }
    Stats stats() const {
        std::lock_guard<std::mutex> l(mu_);
        uint64_t logical = 0;
        for (const auto& [p, e] : entries_) logical += e.logical;
        uint64_t physical = used_ - reserved_;
        return {used_, reserved_, logical, objects_.size(), entries_.size(), logical > physical ? logical-physical : 0};
    }
    bool read_external(const Meta& m, size_t i, int r, void* dst,
                       const std::atomic<bool>* cancel = nullptr) const {
        if (cancel && cancel->load()) return false;
        const auto& b = m.blobs[i];
        const uint64_t n = b.size[r];
        if (!n) return hash_bytes(dst, 0) == b.hash[r];
        const int fd = open(object_path(blob_name(b.hash[r], n)).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) return false;
        struct stat st;
        bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size == n &&
                  read_all(fd, dst, n, 0, cancel) && hash_bytes(dst, n) == b.hash[r] &&
                  (!cancel || !cancel->load());
#ifdef POSIX_FADV_DONTNEED
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
        return ok;
    }
    bool write(Job& j, const std::atomic<bool>* cancel, int& err) {
        std::lock_guard<std::mutex> writer(writer_mu_);
        err = 0;
        if (!manifest_path(j.path)) { err = EINVAL; return false; }
        Meta& m = j.m;
        m.external = true;
        std::map<std::string, Input> inputs;
        for (size_t i = 0; i < m.blobs.size(); ++i) {
            auto& b = m.blobs[i];
            b.hash.resize(m.ng);
            for (int r = 0; r < m.ng; ++r) {
                if (cancel && cancel->load()) { err = ECANCELED; return false; }
                const uint64_t n = b.size[r]; const char* data = j.ptr[i][r];
                b.hash[r] = hash_bytes(data, n);
                if (!n) continue;
                auto [it, fresh] = inputs.emplace(blob_name(b.hash[r], n), Input{n, data});
                if (!fresh && it->second.data != data && memcmp(it->second.data, data, n)) { err = EILSEQ; return false; }
            }
        }
        const auto header = encode_header(m);
        Entry entry;
        entry.external = true; entry.header = header.size(); entry.logical = header.size()+m.total;
        entry.identity = m.header_hash; entry.used = wall_ns();
        describe(entry, m);
        for (const auto& [key, in] : inputs) entry.objects.insert(key);
        Entries pending;
        pending.emplace(j.path, std::move(entry)); // allocate before publishing
        std::set<std::string> fresh;
        {
            std::lock_guard<std::mutex> l(mu_);
            auto old = entries_.find(j.path);
            if (old != entries_.end() && old->second.readers) { err = EBUSY; return false; }
            uint64_t need = header.size();
            for (const auto& [key, in] : inputs) if (!objects_.count(key)) {
                if (in.size > UINT64_MAX-need) { err = EFBIG; return false; }
                fresh.insert(key); need += in.size;
            }
            // Preallocate the new object nodes before mutating refs or the budget.
            std::map<std::string, Object> pending_objects;
            for (const auto& key : fresh) pending_objects.emplace(key, Object{inputs.at(key).size, 1});
            writing_ = j.path;
            // Temporarily retain reused objects before any LRU eviction.
            for (const auto& [key, in] : inputs) if (!fresh.count(key)) ++objects_.at(key).refs;
            bool admitted = false;
            try { admitted = room(need, j.old_path); }
            catch (...) { err = EIO; }
            if (!admitted) {
                for (const auto& [key, in] : inputs) if (!fresh.count(key)) release_ref(key);
                writing_.clear(); ++refusals_; if (!err) err = ENOSPC; return false;
            }
            objects_.merge(pending_objects);
            used_ += need; reserved_ = need;
        }
        bool ok = true;
        try {
            for (const auto& [key, in] : inputs) {
                if (cancel && cancel->load()) { err = ECANCELED; ok = false; break; }
                if (fresh.count(key)) ok = publish_bytes(object_path(key), in.data, in.size, cancel, err);
                else if (!(ok = identical(object_path(key), in, cancel))) err = cancel && cancel->load() ? ECANCELED : EILSEQ;
                if (!ok) break;
            }
            if (ok && !(ok = sync_dir(objects_dir_))) err = errno;
            if (ok) ok = publish_bytes(j.path, header.data(), header.size(), cancel, err);
        } catch (...) { ok = false; err = EIO; }
        {
            std::lock_guard<std::mutex> l(mu_);
            if (ok) {
                // Manifest rename is the commit point. If directory sync
                // fails, keep the published entry accounted, but warn that
                // power-loss durability could not be confirmed.
                if (!sync_dir(root_)) fprintf(stderr, "[qflash] KV dedup: manifest directory fsync failed: %s\n", strerror(errno));
                auto old = entries_.find(j.path);
                if (old != entries_.end()) {
                    // Identical manifest rewrites do not reset learned heat.
                    if (smart_ && matches_entry(old->second,m)) {
                        auto& en = pending.begin()->second;
                        en.heat = old->second.heat; en.heat_at = old->second.heat_at;
                    }
                    erase_entry(old, false);
                }
                entries_.insert(pending.extract(pending.begin()));
            } else {
                used_ -= header.size();
                for (const auto& [key, in] : inputs) release_ref(key);
            }
            reserved_ = 0; writing_.clear();
        }
        return ok;
    }
};

}  // namespace kvd
