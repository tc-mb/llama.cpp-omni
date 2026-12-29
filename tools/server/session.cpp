#include "session.h"
#include "omni.h"

#include <random>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <thread>
#include <vector>

SessionManager::~SessionManager() {
    shutdown();
}

static double now_seconds() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

static int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

std::string SessionManager::generate_uuid() {
    static std::random_device rd;
    static std::mt19937_64 gen(rd());
    static std::uniform_int_distribution<uint64_t> dist;

    uint64_t a = dist(gen);
    uint64_t b = dist(gen);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(16) << a
        << std::setw(16) << b;
    return oss.str();
}

std::string SessionManager::allocate() {
    std::lock_guard<std::mutex> lock(mtx_);

    if (shutting_down_ || (active_ && active_->state != SessionState::CLOSED)) {
        return ""; // fail-fast: only one active session; no new sessions while shutting down
    }

    auto session = std::make_shared<OmniSession>();
    session->session_id = generate_uuid();
    session->state = SessionState::UNINITIALIZED;
    session->created_at = now_seconds();
    // Heartbeats start at allocation; a zero last_progress_ns would make /live
    // report a brand-new session as stalled before its first frame finishes.
    const int64_t t_create_ns = now_ns();
    session->last_input_ns.store(t_create_ns, std::memory_order_relaxed);
    session->last_progress_ns.store(t_create_ns, std::memory_order_relaxed);

    std::string id = session->session_id;
    active_ = std::move(session);
    return id;
}

bool SessionManager::activate(const std::string & session_id, omni_context * octx, bool owns_octx) {
    std::lock_guard<std::mutex> lock(mtx_);

    if (!active_ || active_->session_id != session_id) {
        return false;
    }
    if (active_->state != SessionState::UNINITIALIZED) {
        return false; // already active or closed
    }

    active_->octx = octx;
    active_->owns_octx = owns_octx;
    active_->state = SessionState::ACTIVE;
    return true;
}

OmniSession * SessionManager::get(const std::string & session_id) {
    std::lock_guard<std::mutex> lock(mtx_);

    if (!active_ || active_->session_id != session_id) {
        return nullptr;
    }
    return active_.get();
}

std::shared_ptr<OmniSession> SessionManager::get_shared(const std::string & session_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!active_ || active_->session_id != session_id) {
        return nullptr;
    }
    return active_;
}

void SessionManager::set_close_callback(const std::string & session_id, std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(mtx_);

    if (!active_ || active_->session_id != session_id) {
        return;
    }
    active_->close_ws = std::move(cb);
}

void SessionManager::request_transport_close(const std::string & session_id) {
    std::function<void()> close_ws;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!active_ || active_->session_id != session_id) {
            return;
        }
        close_ws = active_->close_ws;
    }

    if (close_ws) {
        close_ws();
    }
}

void SessionManager::close(const std::string & session_id) {
    std::shared_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);

        if (!active_ || active_->session_id != session_id) {
            return; // not found — caller gets 404
        }

        if (active_->state == SessionState::ACTIVE) {
            active_->state = SessionState::CLOSED;
        }

        to_free = std::move(active_);
    }

    // Release omni_context outside the manager lock. omni_free stops and joins
    // inference threads and can touch shared backend state, so holding mtx_ here
    // can race with WS cleanup or block unrelated lifecycle checks.
    if (to_free && to_free->owns_octx && to_free->octx) {
        omni_free(to_free->octx);
        to_free->octx = nullptr;
    }
    if (to_free && to_free->cleanup_output) {
        to_free->cleanup_output();
        to_free->cleanup_output = {};
    }
}

void SessionManager::on_disconnect() {
    std::shared_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);

        if (!active_ || active_->state == SessionState::CLOSED) {
            return;
        }

        active_->state = SessionState::CLOSED;
        to_free = std::move(active_);
    }

    if (to_free && to_free->owns_octx && to_free->octx) {
        omni_free(to_free->octx);
        to_free->octx = nullptr;
    }
    if (to_free && to_free->cleanup_output) {
        to_free->cleanup_output();
        to_free->cleanup_output = {};
    }
}

void SessionManager::set_output_cleanup(const std::string & session_id, std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (active_ && active_->session_id == session_id) {
        active_->cleanup_output = std::move(cb);
    }
}

size_t SessionManager::register_connection(std::function<void()> wake) {
    size_t id;
    bool wake_now;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        id = ++next_connection_id_;
        connections_.emplace(id, wake);
        wake_now = shutting_down_;
    }
    if (wake_now && wake) {
        wake(); // connections registered after request_shutdown must be woken too
    }
    return id;
}

void SessionManager::unregister_connection(size_t connection_id) {
    std::lock_guard<std::mutex> lock(mtx_);
    connections_.erase(connection_id);
}

void SessionManager::request_shutdown() {
    std::vector<std::function<void()>> wakes;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        shutting_down_ = true;
        for (const auto & entry : connections_) {
            if (entry.second) {
                wakes.push_back(entry.second);
            }
        }
    }
    // Each wake may wait for the peer's Close frame (up to 5 s); issue them in
    // parallel so shutdown time does not grow with the connection count.
    std::vector<std::thread> workers;
    workers.reserve(wakes.size());
    for (const auto & wake : wakes) {
        workers.emplace_back(wake);
    }
    for (auto & worker : workers) {
        worker.join();
    }
}

bool SessionManager::has_active() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_ && active_->state == SessionState::ACTIVE;
}

std::vector<SessionManager::SessionLiveness> SessionManager::liveness_snapshot() const {
    std::vector<SessionLiveness> out;
    std::lock_guard<std::mutex> lock(mtx_);
    if (active_) {
        out.push_back(SessionLiveness{
            active_->session_id,
            active_->state,
            active_->last_input_ns.load(std::memory_order_relaxed),
            active_->last_progress_ns.load(std::memory_order_relaxed),
        });
    }
    return out;
}

void SessionManager::shutdown() {
    std::shared_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        to_free = std::move(active_);
    }

    if (to_free && to_free->owns_octx && to_free->octx) {
        omni_free(to_free->octx);
        to_free->octx = nullptr;
    }
    if (to_free && to_free->cleanup_output) {
        to_free->cleanup_output();
        to_free->cleanup_output = {};
    }
}
