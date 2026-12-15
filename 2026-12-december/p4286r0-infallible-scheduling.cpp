// P4286R0 Verification Suite
//
// Compiles and executes every C++ code block in P4286R0, verifying:
//   - Section 2: off-strand execution of both sequential if (ec) handlers and
//     ~strand_guard() when rescheduling refusal delivers std::error_code on a
//     fallback worker thread, versus race-free execution on the strand and safe
//     fallback resumption for frame-local state with thread-safe handles
//   - Section 4: 3-channel worker_loop::sender with stack-resident
//     set_error_t(std::error_code) classified as a fallible scheduler in C++26,
//     inline set_error caller-thread execution, post-acceptance queue drain,
//     and FIFO stop ordering
//   - Section 5: work_node layout, Executor concept satisfaction, noexcept
//     intrusive home-loop post, synchronous throwing bridge refusal leaving
//     work_item unmoved, on-context symmetric-transfer dispatch, context
//     shutdown destroy, and hybrid awaited offload to bounded_compute_pool
//     returning std::error_code onto the home strand
//
// Build (standalone C++20):
//   cl /std:c++20 /EHsc /W4 p4286r0-infallible-scheduling.cpp
//   g++ -std=c++20 -pthread -Wall -Wextra -Werror p4286r0-infallible-scheduling.cpp
//   clang++ -std=c++20 -pthread -Wall -Wextra -Werror p4286r0-infallible-scheduling.cpp

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <atomic>
#include <cassert>
#include <concepts>
#include <condition_variable>
#include <coroutine>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

// ============================================================================
// Section 2: Fallback Error Delivery Races Thread-Confined Code After co_await
// ============================================================================

namespace sec_2 {

inline int& active_tid() noexcept {
    static int tid = 1;
    return tid;
}

inline int current_tid() noexcept {
    return active_tid();
}

inline std::size_t& recorded_bytes() noexcept {
    static std::size_t total = 0;
    return total;
}

inline void use_bytes(std::size_t n) noexcept {
    recorded_bytes() += n;
}

struct task {
    struct promise_type {
        std::exception_ptr ep;

        task get_return_object() noexcept {
            return task{
                std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { ep = std::current_exception(); }
    };

    std::coroutine_handle<promise_type> h{};

    explicit task(std::coroutine_handle<promise_type> ch) noexcept : h(ch) {}
    task(task&& o) noexcept : h(std::exchange(o.h, {})) {}
    ~task() {
        if (h)
            h.destroy();
    }
};

struct read_result {
    std::error_code ec{};
    std::size_t n = 0;
};

struct socket {
    std::coroutine_handle<> parked{};
    std::error_code completion_ec{};
    std::size_t completion_bytes = 0;

    struct read_awaiter {
        socket* s;
        bool await_ready() const noexcept { return false; }
        void await_suspend(std::coroutine_handle<> h) noexcept {
            s->parked = h;
        }
        read_result await_resume() const noexcept {
            return {s->completion_ec, s->completion_bytes};
        }
    };

    read_awaiter async_read() noexcept { return {this}; }
};

// Verbatim code block from Section 2 of P4286R0:
struct session_state {
    int last_error_tid = 0; // strand-serialized member
};

struct strand_guard {
    int* destroyed_tid;
    ~strand_guard() { *destroyed_tid = current_tid(); } // expects strand
};

task handle_session(socket& sock, session_state& state, int* destroyed_tid) {
    strand_guard guard{destroyed_tid};
    auto [ec, n] = co_await sock.async_read(); // suspends on strand
    if (ec) {
        state.last_error_tid = current_tid();  // runs off-strand on fallback
        co_return;                             // unwinds guard off-strand
    }
    use_bytes(n);
}

// Frame-local state + thread-safe handle guard: safe on fallback thread
struct fd_guard {
    std::atomic<int>* closed_count;
    ~fd_guard() {
        if (closed_count)
            closed_count->fetch_add(1, std::memory_order_relaxed);
    }
};

task handle_frame_local(socket& sock, std::atomic<int>* closed_count) {
    fd_guard fd{closed_count};
    int local_status = 0;
    auto [ec, n] = co_await sock.async_read();
    if (ec) {
        local_status = ec.value();
        (void)local_status;
        co_return;
    }
    use_bytes(n);
}

void verify() {
    constexpr int strand_tid = 1;
    constexpr int worker_tid = 2;

    // Case A: infallible reschedule resumes success on strand_tid
    {
        recorded_bytes() = 0;
        session_state state{};
        int destroyed_tid = 0;
        socket sock;
        active_tid() = strand_tid;
        task t = handle_session(sock, state, &destroyed_tid);
        t.h.resume();
        assert(destroyed_tid == 0);

        sock.completion_bytes = 64;
        active_tid() = strand_tid;
        sock.parked.resume();
        assert(recorded_bytes() == 64);
        assert(state.last_error_tid == 0);
        assert(destroyed_tid == strand_tid);
        assert(!t.h.promise().ep);
    }

    // Case B: I/O error delivered after rescheduling onto strand_tid -> safe
    {
        session_state state{};
        int destroyed_tid = 0;
        socket sock;
        active_tid() = strand_tid;
        task t = handle_session(sock, state, &destroyed_tid);
        t.h.resume();

        sock.completion_ec = std::make_error_code(std::errc::connection_reset);
        active_tid() = strand_tid;
        sock.parked.resume();
        assert(state.last_error_tid == strand_tid);
        assert(destroyed_tid == strand_tid);
    }

    // Case C: rescheduling onto strand_tid fails on worker_tid and delivers
    // std::error_code directly on worker_tid -> both if (ec) and ~strand_guard()
    // execute off-strand
    {
        session_state state{};
        int destroyed_tid = 0;
        socket sock;
        active_tid() = strand_tid;
        task t = handle_session(sock, state, &destroyed_tid);
        t.h.resume();
        assert(destroyed_tid == 0);

        active_tid() = worker_tid;
        sock.completion_ec =
            std::make_error_code(std::errc::operation_canceled);
        sock.parked.resume();

        assert(state.last_error_tid == worker_tid);
        assert(state.last_error_tid != strand_tid);
        assert(destroyed_tid == worker_tid);
        assert(destroyed_tid != strand_tid);
        assert(!t.h.promise().ep);
    }

    // Case D: frame-local state + thread-safe handle guard resumes safely on
    // fallback worker_tid and closes its FD cleanly
    {
        std::atomic<int> closed_count{0};
        socket sock;
        active_tid() = strand_tid;
        task t = handle_frame_local(sock, &closed_count);
        t.h.resume();
        assert(closed_count.load() == 0);

        active_tid() = worker_tid;
        sock.completion_ec =
            std::make_error_code(std::errc::operation_canceled);
        sock.parked.resume();

        assert(closed_count.load() == 1);
        assert(!t.h.promise().ep);
    }
}

} // namespace sec_2

// ============================================================================
// Section 4: Three-Channel Event-Loop Scheduler With std::error_code
// ============================================================================

namespace sec_4 {

namespace execution {
template<class... Sigs>
struct completion_signatures {};
} // namespace execution

struct sender_tag {};
struct operation_state_tag {};
struct set_value_t {};
struct set_error_t {};
struct set_stopped_t {};

template<class Rcvr>
void set_value(Rcvr&& r) noexcept {
    std::forward<Rcvr>(r).set_value();
}

template<class Rcvr, class E>
void set_error(Rcvr&& r, E&& e) noexcept {
    std::forward<Rcvr>(r).set_error(std::forward<E>(e));
}

template<class Rcvr>
void set_stopped(Rcvr&& r) noexcept {
    std::forward<Rcvr>(r).set_stopped();
}

struct never_stop_token {
    static constexpr bool stop_requested() noexcept { return false; }
    static constexpr bool stop_possible() noexcept { return false; }
    bool operator==(never_stop_token const&) const noexcept = default;
};

struct flag_stop_token {
    bool const* flag = nullptr;
    bool stop_requested() const noexcept { return flag && *flag; }
    bool stop_possible() const noexcept { return flag != nullptr; }
    bool operator==(flag_stop_token const&) const noexcept = default;
};

template<class T>
concept unstoppable_token =
    requires(T const tok) {
        { std::bool_constant<(!tok.stop_possible())>{} } -> std::same_as<std::true_type>;
    };

static_assert(unstoppable_token<never_stop_token>);
static_assert(!unstoppable_token<flag_stop_token>);

struct get_stop_token_t {
    template<class Env>
    auto operator()(Env const& e) const noexcept {
        if constexpr (requires { e.query(*this); })
            return e.query(*this);
        else
            return never_stop_token{};
    }
};
inline constexpr get_stop_token_t get_stop_token{};

template<class Env>
using stop_token_of_t = decltype(get_stop_token(std::declval<Env const&>()));

struct get_env_t {
    template<class T>
    auto operator()(T const& t) const noexcept {
        if constexpr (requires { t.get_env(); })
            return t.get_env();
        else {
            struct empty_env {};
            return empty_env{};
        }
    }
};
inline constexpr get_env_t get_env{};

template<class...>
struct env {};

template<class Tag>
struct get_completion_scheduler_t {
    template<class Env>
        requires requires(Env const& e) {
            e.query(std::declval<get_completion_scheduler_t>());
        }
    auto operator()(Env const& e) const noexcept {
        return e.query(*this);
    }
};
template<class Tag>
inline constexpr get_completion_scheduler_t<Tag> get_completion_scheduler{};

template<class Sndr, class Env>
using completion_signatures_of_t = decltype(
    std::remove_cvref_t<Sndr>::template get_completion_signatures<
        std::remove_cvref_t<Sndr>, Env>());

struct schedule_t {
    template<class Sch>
    auto operator()(Sch&& sch) const noexcept {
        return std::forward<Sch>(sch).schedule();
    }
};
inline constexpr schedule_t schedule{};

template<class Sch>
concept scheduler =
    std::copy_constructible<std::remove_cvref_t<Sch>> &&
    std::equality_comparable<std::remove_cvref_t<Sch>> &&
    requires(Sch&& s) {
        { schedule(std::forward<Sch>(s)) };
    };

// N5054 [exec.sched] p8 exposition-only infallible-scheduler concept:
template<class Sch, class Env>
concept infallible_scheduler =
    scheduler<Sch> &&
    (std::same_as<
         execution::completion_signatures<set_value_t()>,
         completion_signatures_of_t<decltype(schedule(std::declval<Sch>())), Env>> ||
     (!unstoppable_token<stop_token_of_t<Env>> &&
      (std::same_as<
           execution::completion_signatures<set_value_t(), set_stopped_t()>,
           completion_signatures_of_t<decltype(schedule(std::declval<Sch>())), Env>> ||
       std::same_as<
           execution::completion_signatures<set_stopped_t(), set_value_t()>,
           completion_signatures_of_t<decltype(schedule(std::declval<Sch>())), Env>>)));

struct inline_scheduler {
    struct inline_sender {
        using sender_concept = sender_tag;
        template<class Self, class... Env>
        static consteval auto get_completion_signatures() noexcept {
            return execution::completion_signatures<set_value_t()>{};
        }
    };
    inline_sender schedule() const noexcept { return {}; }
    bool operator==(inline_scheduler const&) const noexcept = default;
};
static_assert(infallible_scheduler<inline_scheduler, env<>>);

struct worker_loop {
    struct task_node {
        virtual void execute() noexcept {}
        virtual ~task_node() = default;
        task_node* next_ = nullptr;
    };

    struct scheduler {
        worker_loop* ctx_;
        auto schedule() const noexcept;
        bool operator==(scheduler const&) const noexcept = default;
    };

    template<class Rcvr>
    struct operation;

    // Verbatim code block from Section 4 of P4286R0:
    struct sender {
        using sender_concept = sender_tag;
        template<class Self, class... Env>
        static consteval auto get_completion_signatures() noexcept {
            return execution::completion_signatures<
                set_value_t(),                // now running on the loop
                set_error_t(std::error_code), // loop refused submission
                set_stopped_t()>{};           // stop requested before pop
        }
        template<class Tag>
        auto query(get_completion_scheduler_t<Tag>) const noexcept {
            if constexpr (std::same_as<Tag, set_error_t>)
                return inline_scheduler{};
            else
                return scheduler{ctx_};
        }
        auto get_env() const noexcept { return *this; }
        template<class Rcvr>
        operation<Rcvr> connect(Rcvr r) const noexcept;
        worker_loop* ctx_;
    };

    template<class Rcvr>
    struct operation final : task_node {
        using operation_state_concept = operation_state_tag;
        operation(worker_loop* c, Rcvr r) noexcept : ctx_(c), rcvr_(std::move(r)) {}
        operation(operation&&) = delete;
        void start() & noexcept {
            if (!ctx_->push_back(this))
                set_error(std::move(rcvr_),
                    std::make_error_code(std::errc::operation_canceled));
        }
        void execute() noexcept override {
            if (get_stop_token(get_env(rcvr_)).stop_requested())
                set_stopped(std::move(rcvr_));
            else
                set_value(std::move(rcvr_));
        }
        worker_loop* ctx_;
        Rcvr rcvr_;
    };

    worker_loop() : thread_([this] { run(); }) {}
    ~worker_loop() {
        finish();
        if (thread_.joinable())
            thread_.join();
    }

    void finish() noexcept {
        std::unique_lock<std::mutex> lk(mutex_);
        finishing_ = true;
        cv_.notify_one();
    }

    scheduler get_scheduler() noexcept { return {this}; }

    bool push_back(task_node* op) noexcept {
        std::unique_lock<std::mutex> lk(mutex_);
        if (finishing_)
            return false;
        *tail_ = op;
        tail_ = &op->next_;
        cv_.notify_one();
        return true;
    }

    task_node* pop_front() noexcept {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_.wait(lk, [this] { return head_ != nullptr || finishing_; });
        if (!head_)
            return nullptr;
        if (!head_->next_)
            tail_ = &head_;
        return std::exchange(head_, head_->next_);
    }

    void run() noexcept {
        worker_tid_ = std::this_thread::get_id();
        while (task_node* op = pop_front())
            op->execute();
    }

    task_node* head_ = nullptr;
    task_node** tail_ = &head_;
    bool finishing_ = false;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::thread::id worker_tid_{};
    std::thread thread_;
};

inline auto worker_loop::scheduler::schedule() const noexcept {
    return sender{ctx_};
}

template<class Rcvr>
worker_loop::operation<Rcvr> worker_loop::sender::connect(Rcvr r) const noexcept {
    return operation<Rcvr>{ctx_, std::move(r)};
}

// Even without set_error_t, an environment-independent get_completion_signatures()
// advertising set_stopped_t still fails infallible_scheduler<..., env<>>:
struct fixed_stopped_scheduler {
    struct sndr {
        using sender_concept = sender_tag;
        template<class Self, class... Env>
        static consteval auto get_completion_signatures() noexcept {
            return execution::completion_signatures<
                set_value_t(),
                set_stopped_t()>{};
        }
    };
    sndr schedule() const noexcept { return {}; }
    bool operator==(fixed_stopped_scheduler const&) const noexcept = default;
};

// LWG 4476 / P3941R4 run_loop pattern: environment-dependent get_completion_signatures
struct run_loop_scheduler {
    struct sndr {
        using sender_concept = sender_tag;
        template<class Self, class Env>
        static consteval auto get_completion_signatures() noexcept {
            if constexpr (unstoppable_token<stop_token_of_t<Env>>)
                return execution::completion_signatures<set_value_t()>{};
            else
                return execution::completion_signatures<set_value_t(), set_stopped_t()>{};
        }
    };
    sndr schedule() const noexcept { return {}; }
    bool operator==(run_loop_scheduler const&) const noexcept = default;
};

// Compile-time proofs for Section 4 Finding 1:
static_assert(scheduler<worker_loop::scheduler>);
static_assert(!infallible_scheduler<worker_loop::scheduler, env<>>);
static_assert(!infallible_scheduler<fixed_stopped_scheduler, env<>>);
static_assert(infallible_scheduler<run_loop_scheduler, env<>>);

struct stop_env {
    flag_stop_token tok;
    flag_stop_token query(get_stop_token_t) const noexcept { return tok; }
};

struct probe_rcvr {
    stop_env env_val{};
    std::mutex* m = nullptr;
    std::condition_variable* cv = nullptr;
    bool* done = nullptr;
    int* channel = nullptr; // 1 = value, 2 = error, 3 = stopped
    std::error_code* out_ec = nullptr;
    std::thread::id* ran_tid = nullptr;
    int* seq_counter = nullptr;
    int* my_seq = nullptr;

    stop_env get_env() const noexcept { return env_val; }

    void finish_with(int ch) noexcept {
        if (ran_tid)
            *ran_tid = std::this_thread::get_id();
        if (seq_counter && my_seq)
            *my_seq = ++(*seq_counter);
        if (channel)
            *channel = ch;
        if (m && cv && done) {
            std::lock_guard<std::mutex> lk(*m);
            *done = true;
            cv->notify_one();
        }
    }

    void set_value() noexcept { finish_with(1); }
    void set_error(std::error_code ec) noexcept {
        if (out_ec)
            *out_ec = ec;
        finish_with(2);
    }
    void set_stopped() noexcept { finish_with(3); }
};

void verify() {
    auto const main_tid = std::this_thread::get_id();

    // Finding 2: get_completion_scheduler<set_error_t> returns inline_scheduler
    {
        worker_loop loop;
        auto sch = loop.get_scheduler();
        auto sndr = schedule(sch);
        static_assert(std::same_as<
            decltype(get_completion_scheduler<set_error_t>(sndr.get_env())),
            inline_scheduler>);
        static_assert(std::same_as<
            decltype(get_completion_scheduler<set_value_t>(sndr.get_env())),
            worker_loop::scheduler>);
        static_assert(std::same_as<
            decltype(get_completion_scheduler<set_stopped_t>(sndr.get_env())),
            worker_loop::scheduler>);
    }

    // Finding 3 & 4: Accepted items drain infallibly; pre-cancelled start() still
    // enqueues behind earlier items in the queue (head-of-line pinning)
    {
        worker_loop loop;
        std::mutex gate_m;
        std::condition_variable gate_cv;
        bool release_head = false;

        struct blocking_node : worker_loop::task_node {
            std::mutex* m;
            std::condition_variable* cv;
            bool* go;
            int* seq_counter;
            int* head_seq;
            void execute() noexcept override {
                std::unique_lock<std::mutex> lk(*m);
                cv->wait(lk, [this] { return *go; });
                *head_seq = ++(*seq_counter);
            }
        };

        int seq_counter = 0;
        int head_seq = 0;
        blocking_node blocker;
        blocker.m = &gate_m;
        blocker.cv = &gate_cv;
        blocker.go = &release_head;
        blocker.seq_counter = &seq_counter;
        blocker.head_seq = &head_seq;
        bool const pushed = loop.push_back(&blocker);
        assert(pushed);

        bool stop_flag = true; // already cancelled BEFORE start()!
        std::mutex done_m;
        std::condition_variable done_cv;
        bool cancel_done = false;
        int cancel_channel = 0;
        int cancel_seq = 0;
        std::thread::id cancel_tid{};

        auto op = schedule(loop.get_scheduler()).connect(
            probe_rcvr{
                stop_env{flag_stop_token{&stop_flag}},
                &done_m, &done_cv, &cancel_done,
                &cancel_channel, nullptr, &cancel_tid,
                &seq_counter, &cancel_seq});
        op.start();

        // Still pinned behind blocker while blocker is parked:
        {
            std::lock_guard<std::mutex> lk(done_m);
            assert(!cancel_done);
        }

        // Release head-of-line blocker; cancelled op drains second on worker thread:
        {
            std::lock_guard<std::mutex> lk(gate_m);
            release_head = true;
            gate_cv.notify_one();
        }
        {
            std::unique_lock<std::mutex> lk(done_m);
            done_cv.wait(lk, [&] { return cancel_done; });
        }
        assert(head_seq == 1);
        assert(cancel_seq == 2);
        assert(cancel_channel == 3);
        assert(cancel_tid != main_tid);
    }

    // Finding 2: After finish(), start() refuses synchronously with allocation-free
    // std::error_code and runs set_error inline on the caller's thread (main_tid)
    {
        worker_loop loop;
        loop.finish();

        int err_channel = 0;
        std::error_code err_ec{};
        std::thread::id err_tid{};
        auto op = schedule(loop.get_scheduler()).connect(
            probe_rcvr{
                stop_env{}, nullptr, nullptr, nullptr,
                &err_channel, &err_ec, &err_tid, nullptr, nullptr});
        op.start();
        assert(err_channel == 2);
        assert(err_ec == std::errc::operation_canceled);
        assert(err_tid == main_tid);
    }
}

} // namespace sec_4

// ============================================================================
// Section 5: Scoping P4003R4 Continuation Executors Alongside Fallible Schedulers
// ============================================================================

namespace sec_5 {

inline int& active_tid() noexcept {
    static int tid = 1;
    return tid;
}

inline int current_tid() noexcept {
    return active_tid();
}

class execution_context {};

class work_item {
    struct work_node* node_ = nullptr;

public:
    work_item() = default;
    explicit work_item(struct work_node* n) noexcept : node_(n) {}
    work_item(work_item&& o) noexcept
        : node_(std::exchange(o.node_, nullptr)) {}
    work_item& operator=(work_item&& o) noexcept;
    ~work_item();

    explicit operator bool() const noexcept { return node_ != nullptr; }
    struct work_node* release() noexcept {
        return std::exchange(node_, nullptr);
    }
    void reset() noexcept;
};

class coro_chain : public work_item {
    std::coroutine_handle<> h_{};

public:
    coro_chain() = default;
    coro_chain(struct work_node* n, std::coroutine_handle<> h) noexcept
        : work_item(n), h_(h) {}

    std::coroutine_handle<> release_handle() noexcept {
        (void)this->release();
        return std::exchange(h_, {});
    }
};

// Verbatim code block 1 from Section 5 of P4286R0:
struct work_node {
    void (*resume)(work_node*) = nullptr;
    void (*destroy)(work_node*) = nullptr;
    work_node* next = nullptr;
};

template<class E>
concept Executor =
    std::is_nothrow_copy_constructible_v<E> &&
    std::is_nothrow_move_constructible_v<E> &&
    requires(E const& ce, E const& ce2, coro_chain c, work_item w) {
        { ce == ce2 } noexcept -> std::convertible_to<bool>;
        { ce.context() } noexcept;
        requires std::is_lvalue_reference_v<decltype(ce.context())> &&
            std::derived_from<
                std::remove_reference_t<decltype(ce.context())>,
                execution_context>;
        { ce.on_work_started() } noexcept;
        { ce.on_work_finished() } noexcept;
        { ce.dispatch(std::move(c)) } -> std::same_as<std::coroutine_handle<>>;
        { ce.post(std::move(w)) };
    };

static_assert(std::is_standard_layout_v<work_node>);
static_assert(sizeof(work_node) == 3 * sizeof(void*));

inline work_item& work_item::operator=(work_item&& o) noexcept {
    if (this != &o) {
        reset();
        node_ = std::exchange(o.node_, nullptr);
    }
    return *this;
}

inline work_item::~work_item() {
    reset();
}

inline void work_item::reset() noexcept {
    if (auto* n = std::exchange(node_, nullptr))
        n->destroy(n);
}

// Native unbounded intrusive home loop: post() is noexcept
struct home_loop_context : execution_context {
    work_node* head = nullptr;
    work_node* tail = nullptr;
    bool in_thread = false;
    int loop_tid = 1;
    std::size_t work_count = 0;

    ~home_loop_context() {
        while (head) {
            auto* n = std::exchange(head, head->next);
            n->destroy(n);
        }
    }

    void run() noexcept {
        in_thread = true;
        active_tid() = loop_tid;
        while (head) {
            auto* n = std::exchange(head, head->next);
            if (!head)
                tail = nullptr;
            n->resume(n);
        }
        in_thread = false;
    }

    struct executor_type {
        home_loop_context* ctx;

        bool operator==(executor_type const&) const noexcept = default;
        home_loop_context& context() const noexcept { return *ctx; }
        void on_work_started() const noexcept { ++ctx->work_count; }
        void on_work_finished() const noexcept { --ctx->work_count; }

        std::coroutine_handle<> dispatch(coro_chain&& c) const noexcept {
            if (ctx->in_thread)
                return c.release_handle();
            post(std::move(c));
            return std::noop_coroutine();
        }

        void post(work_item&& w) const noexcept {
            auto* n = w.release();
            n->next = nullptr;
            if (!ctx->tail)
                ctx->head = ctx->tail = n;
            else
                ctx->tail = ctx->tail->next = n;
        }
    };

    executor_type get_executor() noexcept { return {this}; }
};

static_assert(Executor<home_loop_context::executor_type>);
static_assert(noexcept(
    std::declval<home_loop_context::executor_type const&>().post(
        std::declval<work_item>())));

// Potentially throwing bridge/sync adapter satisfying the same Executor concept
struct bridge_context : execution_context {
    home_loop_context* target = nullptr;
    bool reject_post = false;

    struct executor_type {
        bridge_context* ctx;

        bool operator==(executor_type const&) const noexcept = default;
        bridge_context& context() const noexcept { return *ctx; }
        void on_work_started() const noexcept {}
        void on_work_finished() const noexcept {}

        std::coroutine_handle<> dispatch(coro_chain&& c) const {
            post(std::move(c));
            return std::noop_coroutine();
        }

        void post(work_item&& w) const {
            if (ctx->reject_post)
                throw std::runtime_error("bridge rejected submission");
            ctx->target->get_executor().post(std::move(w));
        }
    };

    executor_type get_executor() noexcept { return {this}; }
};

static_assert(Executor<bridge_context::executor_type>);

struct session_state {
    int last_error_tid = 0;
    int rows = 0;
};

struct task {
    struct promise_type : work_node {
        home_loop_context::executor_type home_ex{nullptr};
        std::exception_ptr ep{};

        promise_type() noexcept {
            this->resume = [](work_node* p) {
                auto* pr = static_cast<promise_type*>(p);
                std::coroutine_handle<promise_type>::from_promise(*pr).resume();
            };
            this->destroy = [](work_node* p) {
                auto* pr = static_cast<promise_type*>(p);
                std::coroutine_handle<promise_type>::from_promise(*pr).destroy();
            };
        }

        task get_return_object() noexcept {
            return task{
                std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { ep = std::current_exception(); }
    };

    std::coroutine_handle<promise_type> h{};

    explicit task(std::coroutine_handle<promise_type> ch) noexcept : h(ch) {}
    task(task&& o) noexcept : h(std::exchange(o.h, {})) {}
    ~task() {
        if (h)
            h.destroy();
    }
};

struct bounded_compute_pool {
    bool reject = false;
    int pool_tid = 3;

    template<class Fn>
    struct offload_awaiter {
        bounded_compute_pool* pool;
        Fn fn;
        std::error_code ec{};
        int result = 0;

        bool await_ready() const noexcept { return false; }

        void await_suspend(
            std::coroutine_handle<task::promise_type> h) noexcept {
            active_tid() = pool->pool_tid;
            if (pool->reject) {
                ec = std::make_error_code(
                    std::errc::resource_unavailable_try_again);
            } else {
                result = fn();
            }
            auto& pr = h.promise();
            pr.home_ex.post(coro_chain{&pr, h});
        }

        std::pair<std::error_code, int> await_resume() const noexcept {
            return {ec, result};
        }
    };

    template<class Fn>
    offload_awaiter<Fn> submit(Fn fn) noexcept {
        return {this, std::move(fn)};
    }
};

// Verbatim code block 2 from Section 5 of P4286R0:
task run_query(bounded_compute_pool& pool, session_state& state) {
    auto [ec, rows] = co_await pool.submit([] { return 42; });
    if (ec) {
        state.last_error_tid = current_tid(); // runs on home strand
        co_return;
    }
    state.rows = rows;
}

void verify() {
    struct counted_node : work_node {
        int resumed = 0;
        int destroyed = 0;
        counted_node() {
            this->resume = [](work_node* p) {
                ++static_cast<counted_node*>(p)->resumed;
            };
            this->destroy = [](work_node* p) {
                ++static_cast<counted_node*>(p)->destroyed;
            };
        }
    };

    // 1. Synchronous bridge rejection throws and leaves w unmoved
    counted_node n1;
    {
        home_loop_context home;
        bridge_context bridge;
        bridge.target = &home;
        bridge.reject_post = true;
        work_item item{&n1};
        bool threw = false;
        try {
            bridge.get_executor().post(std::move(item));
        } catch (std::runtime_error const&) {
            threw = true;
        }
        assert(threw);
        assert(static_cast<bool>(item));
    }
    assert(n1.resumed == 0 && n1.destroyed == 1);

    // 2. Native noexcept home loop post + run() invokes resume() infallibly
    counted_node n2;
    {
        home_loop_context ctx;
        ctx.get_executor().post(work_item{&n2});
        assert(n2.resumed == 0 && n2.destroyed == 0);
        ctx.run();
        assert(n2.resumed == 1 && n2.destroyed == 0);
    }

    // 3. dispatch() returns handle inline on-context, defers via post off-context
    counted_node n3;
    {
        home_loop_context ctx;
        auto ex = ctx.get_executor();
        auto h_off = ex.dispatch(coro_chain{&n3, std::noop_coroutine()});
        assert(h_off == std::noop_coroutine());
        ctx.run();
        assert(n3.resumed == 1);

        ctx.in_thread = true;
        counted_node n4;
        bounded_compute_pool dummy_pool{false, 3};
        session_state dummy_state{};
        task target = run_query(dummy_pool, dummy_state);
        auto h_on = ex.dispatch(coro_chain{&n4, target.h});
        assert(h_on == target.h);
        assert(h_on != std::noop_coroutine());
        assert(n4.resumed == 0 && n4.destroyed == 0);
    }

    // 4. Context shutdown destroys unresumed queued items via work_node::destroy
    counted_node n5;
    {
        home_loop_context ctx;
        ctx.get_executor().post(work_item{&n5});
        assert(n5.destroyed == 0);
    }
    assert(n5.resumed == 0 && n5.destroyed == 1);

    // 5. Hybrid offload: bounded_compute_pool success resumes on home strand
    {
        constexpr int strand_tid = 1;
        home_loop_context home;
        home.loop_tid = strand_tid;
        bounded_compute_pool pool{false, 3};
        session_state state{};

        active_tid() = strand_tid;
        task t = run_query(pool, state);
        t.h.promise().home_ex = home.get_executor();
        t.h.resume();
        assert(active_tid() == 3); // pool ran on pool_tid and posted to home

        home.run();
        assert(state.rows == 42);
        assert(state.last_error_tid == 0);
        assert(!t.h.promise().ep);
    }

    // 6. Hybrid offload: bounded_compute_pool refusal delivers std::error_code
    //    back onto the home strand via noexcept post -> if (ec) runs on strand
    {
        constexpr int strand_tid = 1;
        home_loop_context home;
        home.loop_tid = strand_tid;
        bounded_compute_pool pool{true, 3};
        session_state state{};

        active_tid() = strand_tid;
        task t = run_query(pool, state);
        t.h.promise().home_ex = home.get_executor();
        t.h.resume();
        assert(active_tid() == 3); // pool refused on pool_tid and posted to home

        home.run();
        assert(state.rows == 0);
        assert(state.last_error_tid == strand_tid);
        assert(!t.h.promise().ep);
    }
}

} // namespace sec_5

int main() {
    sec_2::verify();
    sec_4::verify();
    sec_5::verify();
    std::puts("P4286R0 verification suite: ALL TESTS PASSED.");
    return 0;
}

