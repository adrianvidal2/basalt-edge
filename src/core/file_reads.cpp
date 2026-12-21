// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr uint32_t kPiece = 512u << 10;  // 512 KiB unbuffered read: higher NVMe QD on few-miss decode layers
constexpr int kDepth = 64;               // pieces in flight: saturates PCIe 4.0/5.0 NVMe controllers via io_uring
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr size_t kStage = kPiece + kAlign;   // a piece and the alignment its ends round out to

}  // namespace

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        {
            std::lock_guard<std::mutex> g(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere) {
    fd_ = fd;
    std::string why;
    if (direct_.open(path, why, kReaders, mapped_elsewhere)) {
        stage_ = (uint8_t*) platform::alloc_aligned(kStage * kDepth, kAlign);
        if (stage_ == nullptr) {
            err = "cannot allocate the file read buffers";
            return false;
        }
    } else {
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_.assign(blobs.begin(), blobs.end());
        ready_blobs_.clear();
        ready_pos_ = 0;
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    ready_pos_ = ready_blobs_.size();
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

int FileReads::wait_ready(std::vector<int>& out, std::string& err) {
    out.clear();
    if (!started_) return 0;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return ready_pos_ < ready_blobs_.size() || done_; });
    if (ready_pos_ < ready_blobs_.size()) {
        out.insert(out.end(), ready_blobs_.begin() + (ptrdiff_t) ready_pos_, ready_blobs_.end());
        ready_pos_ = ready_blobs_.size();
        return (int) out.size();
    }
    started_ = false;
    if (ok_) return 0;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return -1;
}

void FileReads::notify_blob(int blob_idx) {
    {
        std::lock_guard<std::mutex> g(mu_);
        ready_blobs_.push_back(blob_idx);
    }
    cv_.notify_one();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    bool ok = true;
    for (size_t bi = 0; bi < blobs.size(); ++bi) {
        const Blob& b = blobs[bi];
        const bool bok = platform::pread_all(fd_, b.dst, b.bytes, b.off);
        ok = bok && ok;
        if (bok) notify_blob((int) bi);
    }
    return ok;
}

// Each blob in aligned pieces submitted in batches; a landed piece's wanted bytes are copied to their place and its
// buffer takes the next piece. Once all pieces of a blob land, its index is published immediately for streaming CPU work.
// A piece the unbuffered read fails goes through the file cache.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    pieces_.clear();
    blob_left_.assign(blobs.size(), 0);
    blob_ok_.assign(blobs.size(), 1);
    for (size_t bi = 0; bi < blobs.size(); ++bi) {
        const Blob& b = blobs[bi];
        const uint64_t end = b.off + b.bytes;
        uint32_t cnt = 0;
        for (uint64_t at = b.off / kAlign * kAlign; at < end; at += kPiece) {
            const uint64_t lo = std::max(at, b.off), hi = std::min(at + kPiece, end);
            const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
            uint8_t* dst = b.dst + (lo - b.off);
            // the O_DIRECT contract holds: land the piece in its slot, no staging copy
            const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
            pieces_.push_back({at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst,
                               (uint32_t) bi, direct});
            ++cnt;
        }
        blob_left_[bi] = cnt;
        if (cnt == 0) notify_blob((int) bi);
    }
    bool ok = true;
    const auto finish_piece = [&](const Piece& p, bool pok) {
        if (!pok) {
            ok = false;
            blob_ok_[p.blob_idx] = 0;
        }
        if (--blob_left_[p.blob_idx] == 0 && blob_ok_[p.blob_idx]) {
            notify_blob((int) p.blob_idx);
        }
    };
    const auto by_cache = [&](const Piece& p) {
        const bool pok = platform::pread_all(fd_, p.dst, p.copy, p.at + p.skip);
        finish_piece(p, pok);
    };
    size_t next = 0;
    int in_flight = 0;
    int piece_of[kDepth] = {};
    bool active[kDepth] = {};
    int free_slots[kDepth] = {};
    int n_free = 0;
    for (int buf = 0; buf < kDepth; ++buf) free_slots[n_free++] = buf;
    platform::ReadRequest reqs[kDepth];
    int req_buf[kDepth] = {};
    int req_piece[kDepth] = {};
    std::string err;
    const auto submit_avail = [&]() {
        while (n_free > 0 && next < pieces_.size()) {
            int nb = 0;
            while (nb < n_free && next < pieces_.size()) {
                const int buf = free_slots[nb];
                const size_t i = next++;
                const Piece& pc = pieces_[i];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * kStage;
                reqs[nb] = platform::ReadRequest{pc.at, into, pc.length, (uint64_t) buf};
                req_buf[nb] = buf;
                req_piece[nb] = (int) i;
                ++nb;
            }
            const size_t acc = direct_.submit_batch(reqs, (size_t) nb, err);
            for (size_t j = 0; j < acc; ++j) {
                const int buf = req_buf[j];
                piece_of[buf] = req_piece[j];
                active[buf] = true;
                ++in_flight;
            }
            // Compact remaining free slots: keep any slots rejected by submit_batch plus untouched free_slots[nb..n_free-1]
            int keep = 0;
            for (int j = (int) acc; j < nb; ++j) {
                by_cache(pieces_[(size_t) req_piece[j]]);
                free_slots[keep++] = req_buf[j];
            }
            for (int j = nb; j < n_free; ++j) free_slots[keep++] = free_slots[j];
            n_free = keep;
        }
    };
    submit_avail();
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf) {
                if (active[buf]) {
                    by_cache(pieces_[(size_t) piece_of[buf]]);
                    active[buf] = false;
                }
            }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG) continue;
            if (done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false;
            --in_flight;
            free_slots[n_free++] = buf;
            if (done[c].ok && p.direct && done[c].bytes == p.length) {
                finish_piece(p, true);
            } else if (done[c].ok && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * kStage + p.skip, p.copy);
                finish_piece(p, true);
            } else {
                by_cache(p);
            }
        }
        submit_avail();
    }
    return ok;
}

}  // namespace basalt::core
