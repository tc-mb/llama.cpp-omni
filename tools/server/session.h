#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <map>
#include <memory>
#include <mutex>
#include <functional>
#include <vector>

struct omni_context;

enum class SessionMode {
    FULL_DUPLEX,
    TURN_BASED,
};

enum class SessionState {
    UNINITIALIZED,
    ACTIVE,
    CLOSED,
};

struct OmniSession {
    std::string session_id;
    SessionState state = SessionState::UNINITIALIZED;
    SessionMode mode = SessionMode::FULL_DUPLEX;
    omni_context * octx = nullptr;
    bool owns_octx = false;
    double created_at = 0.0;
    // Liveness heartbeats: steady_clock ns, only used by GET /live to detect a
    // stalled session; never part of the control flow. last_input_ns is stamped
    // by the read thread when a duplex frame is received, last_progress_ns by
    // the decode thread and model callbacks when something is actually produced.
    // Both start at session allocation time so a fresh session is not reported
    // as stalled before its first frame finishes.
    std::atomic<int64_t> last_input_ns{0};
    std::atomic<int64_t> last_progress_ns{0};
    std::function<void()> close_ws;
    // Session-owned output directory cleanup (or save). Called after the omni
    // context and its worker threads have been released.
    std::function<void()> cleanup_output;
};

// SessionManager — manages the single active backend session.
// Protocol constraint: at most one active session per backend.
class SessionManager {
public:
    ~SessionManager();

    // Allocate a new session (UNINITIALIZED state). Returns session_id.
    // Fails if an active session already exists.
    std::string allocate();

    // Activate a session after successful init. Sets octx pointer.
    bool activate(const std::string & session_id, omni_context * octx, bool owns_octx);

    // Get a session by id. Returns nullptr if not found.
    OmniSession * get(const std::string & session_id);

    // Shared handle for callbacks that may outlive the session lookup
    // (liveness heartbeats).
    std::shared_ptr<OmniSession> get_shared(const std::string & session_id);

    // Register/trigger transport close without holding the manager lock while
    // invoking the callback.
    void set_close_callback(const std::string & session_id, std::function<void()> cb);
    void request_transport_close(const std::string & session_id);

    // Close and forget a session. Releases omni_context if owned.
    void close(const std::string & session_id);

    // Handle WS disconnect — auto-close active session.
    void on_disconnect();

    // Check if an active session exists.
    bool has_active() const;

    // Register the session's output directory cleanup/save callback.
    void set_output_cleanup(const std::string & session_id, std::function<void()> cb);

    // Open WS connections register a wake callback so server shutdown can close
    // them (a handler blocked in ws.read() otherwise keeps listen() alive).
    size_t register_connection(std::function<void()> wake);
    void unregister_connection(size_t connection_id);
    void request_shutdown();

    // Close all sessions (shutdown cleanup).
    void shutdown();

    // Snapshot of one session's liveness fields for GET /live.
    struct SessionLiveness {
        std::string  id;
        SessionState state;
        int64_t      last_input_ns;
        int64_t      last_progress_ns;
    };
    // Read-only snapshot: copies the small fields under mtx_ and returns; never
    // takes exec_mtx or calls into the model, so it returns even if inference hangs.
    std::vector<SessionLiveness> liveness_snapshot() const;

private:
    mutable std::mutex mtx_;
    std::shared_ptr<OmniSession> active_;
    std::map<size_t, std::function<void()>> connections_;
    size_t next_connection_id_ = 0;
    bool shutting_down_ = false;
    std::string generate_uuid();
};
