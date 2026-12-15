// P4045R0 Verification Suite:
// "Fourteen Languages, One Task Shape: Evaluating C++26 std::execution::task"
//
// Compiles and executes every C++ code block in P4045R0, verifying:
//   - Section 3: pure-sender read_frame over std::execution::just, let_value,
//     and then (success, fragmented reads, empty payload, and premature EOF)
//   - Section 4 Listing A: 5-layer std::execution::task<T, custom_env> stack
//     with std::allocator_arg_t, pmr_alloc, any_read_sender_stream, and
//     Environment signature splits
//   - Section 4 Listing B: 5-layer capy::task<T> stack with safe_resume,
//     capy::any_read_stream, capy::mutable_buffer, and capy::make_buffer
//     (zero allocator parameters in signatures, zero steady-state frame allocs)
//   - Section 6: unguarded resume() TLS slot leak vs. safe_resume restoration,
//     non-elidable virtual HALO boundary, and task<T, Environment> type splits
//
// Build against NVIDIA/stdexec (self-contained Capy subset):
//   g++ -std=c++23 -O2 -pthread -Wall -Wextra -Werror
//       -I<stdexec>/include p4045r0-async-design-comparison.cpp
//   clang++ -std=c++23 -O2 -Wall -Wextra -Werror
//       -I<stdexec>/include p4045r0-async-design-comparison.cpp
//   cl /std:c++latest /Zc:__cplusplus /Zc:preprocessor /EHsc /O2 /W4
//       /I<stdexec>/include p4045r0-async-design-comparison.cpp
//
// Build against NVIDIA/stdexec + Boost.Capy:
//   g++ -std=c++23 -O2 -pthread -Wall -Wextra -Werror
//       -DBOOST_CAPY_STATIC_LINK -DBOOST_CAPY_NO_LIB
//       -I<stdexec>/include -I<capy>/include
//       p4045r0-async-design-comparison.cpp <build>/libboost_capy.a

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <concepts>
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#define P4045_NOINLINE __declspec(noinline)
#else
#define P4045_NOINLINE __attribute__((noinline))
#endif

#if defined(_MSVC_LANG) && _MSVC_LANG > __cplusplus
#define P4045_CXX_VERSION _MSVC_LANG
#else
#define P4045_CXX_VERSION __cplusplus
#endif

// ============================================================================
// C++26 std::execution / NVIDIA/stdexec Detection
// ============================================================================

#if defined(__cpp_lib_senders)
#include <execution>
#elif defined(__has_include) && __has_include(<stdexec/execution.hpp>) && P4045_CXX_VERSION >= 202302L
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-local-typedef"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-local-typedefs"
#endif
#include <stdexec/execution.hpp>
#include <exec/any_sender_of.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace std {

using stdexec::get_allocator;
using stdexec::get_stop_token;

namespace this_thread {
using stdexec::sync_wait;
} // namespace this_thread

namespace execution {
using stdexec::completion_signatures;
using stdexec::connect;
using stdexec::env;
using stdexec::env_of_t;
using stdexec::get_env;
using stdexec::get_scheduler;
using stdexec::get_start_scheduler;
using stdexec::inline_scheduler;
using stdexec::just;
using stdexec::just_error;
using stdexec::just_stopped;
using stdexec::let_value;
using stdexec::operation_state_tag;
using stdexec::prop;
using stdexec::receiver_tag;
using stdexec::schedule;
using stdexec::scheduler;
using stdexec::sender;
using stdexec::sender_tag;
using stdexec::set_error;
using stdexec::set_error_t;
using stdexec::set_stopped;
using stdexec::set_stopped_t;
using stdexec::set_value;
using stdexec::set_value_t;
using stdexec::start;
using stdexec::task;
using stdexec::then;
using stdexec::write_env;
} // namespace execution

} // namespace std
#else
#error "P4045R0 requires C++26 <execution> or NVIDIA/stdexec (-std=c++23 -I<stdexec>/include)."
#endif

// ============================================================================
// Boost.Capy Detection or Self-Contained Capy Subset
// ============================================================================

#if defined(__has_include) && __has_include(<boost/capy.hpp>)
#define P4045_CAPY_MODE "Boost.Capy"
#include <boost/capy.hpp>
#include <boost/capy/io/read.hpp>
#include <boost/capy/test/stream.hpp>
#else
#define P4045_CAPY_MODE "embedded Capy subset"

namespace boost {
namespace capy {

namespace detail {
P4045_NOINLINE inline std::pmr::memory_resource*&
current_frame_allocator_ref() noexcept
{
    static thread_local std::pmr::memory_resource* mr = nullptr;
    return mr;
}
} // namespace detail

inline std::pmr::memory_resource*
get_current_frame_allocator() noexcept
{
    return detail::current_frame_allocator_ref();
}

inline void
set_current_frame_allocator(std::pmr::memory_resource* mr) noexcept
{
    detail::current_frame_allocator_ref() = mr;
}

template<class... Ts>
using results = std::tuple<std::error_code, Ts...>;

namespace error {
enum class test_errc
{
    eof = 1
};

inline std::error_category const& test_category() noexcept
{
    struct cat final : std::error_category
    {
        char const* name() const noexcept override { return "capy-test"; }
        std::string message(int ev) const override
        {
            return ev == 1 ? "end of file" : "unknown";
        }
    };
    static cat instance;
    return instance;
}

inline std::error_code make_error_code(test_errc e) noexcept
{
    return {static_cast<int>(e), test_category()};
}
} // namespace error

namespace cond {
inline std::error_code const eof = error::make_error_code(error::test_errc::eof);
} // namespace cond

class mutable_buffer
{
    void* p_ = nullptr;
    std::size_t n_ = 0;

public:
    mutable_buffer() = default;
    constexpr mutable_buffer(void* p, std::size_t n) noexcept : p_(p), n_(n) {}
    constexpr void* data() const noexcept { return p_; }
    constexpr std::size_t size() const noexcept { return n_; }
};

template<class T>
concept MutableBufferSequence = std::convertible_to<T, mutable_buffer>;

template<std::ranges::contiguous_range R>
    requires (!std::is_const_v<std::remove_reference_t<
        std::ranges::range_reference_t<R>>>) &&
        std::is_trivially_copyable_v<std::ranges::range_value_t<R>>
[[nodiscard]] constexpr mutable_buffer
make_buffer(R&& r) noexcept
{
    auto n = std::ranges::size(r);
    return mutable_buffer(
        n ? std::ranges::data(r) : nullptr,
        n * sizeof(std::ranges::range_value_t<R>));
}

[[nodiscard]] constexpr mutable_buffer
make_buffer(void* p, std::size_t n) noexcept
{
    return mutable_buffer(p, n);
}

class execution_context;

struct work_node
{
    void (*resume)(work_node*) = nullptr;
    void (*destroy)(work_node*) noexcept = nullptr;
    work_node* next = nullptr;
};

class work_item
{
    work_node* node_ = nullptr;

public:
    work_item() = default;
    explicit work_item(work_node* n) noexcept : node_(n) {}
    work_item(work_item&& o) noexcept : node_(std::exchange(o.node_, nullptr)) {}
    work_item& operator=(work_item&& o) noexcept
    {
        if (this != &o)
        {
            reset();
            node_ = std::exchange(o.node_, nullptr);
        }
        return *this;
    }
    ~work_item() { reset(); }
    work_item(work_item const&) = delete;
    work_item& operator=(work_item const&) = delete;

    explicit operator bool() const noexcept { return node_ != nullptr; }
    void reset() noexcept
    {
        if (auto* n = std::exchange(node_, nullptr))
            n->destroy(n);
    }
    void resume()
    {
        auto* n = std::exchange(node_, nullptr);
        n->resume(n);
    }
};

class chain_state;

class [[nodiscard]] coro_chain : public work_item
{
    std::coroutine_handle<> h_{};
    chain_state* st_ = nullptr;

public:
    coro_chain() = default;
    explicit coro_chain(std::coroutine_handle<> h, chain_state* s) noexcept
        : h_(h), st_(s) {}
    coro_chain(coro_chain&& o) noexcept
        : work_item(std::move(o))
        , h_(std::exchange(o.h_, {}))
        , st_(std::exchange(o.st_, nullptr)) {}
    coro_chain& operator=(coro_chain&& o) noexcept
    {
        work_item::operator=(std::move(o));
        h_ = std::exchange(o.h_, {});
        st_ = std::exchange(o.st_, nullptr);
        return *this;
    }
    explicit operator bool() const noexcept { return static_cast<bool>(h_); }
    [[nodiscard]] std::coroutine_handle<> release_handle() noexcept
    {
        st_ = nullptr;
        return std::exchange(h_, {});
    }
    chain_state* state() const noexcept { return st_; }
};

class chain_state
{
public:
    coro_chain bind_and_park(std::coroutine_handle<> h) noexcept
    {
        return coro_chain(h, this);
    }
};

class execution_context
{
public:
    virtual ~execution_context() = default;
};

namespace detail {
struct executor_vtable
{
    execution_context& (*context)(void const*) noexcept;
    void (*on_work_started)(void const*) noexcept;
    void (*on_work_finished)(void const*) noexcept;
    void (*post)(void const*, work_item&&);
    std::coroutine_handle<> (*dispatch)(void const*, coro_chain&&);
    bool (*equals)(void const*, void const*) noexcept;
};
} // namespace detail

class executor_ref
{
    void const* ex_ = nullptr;
    detail::executor_vtable const* vt_ = nullptr;

    template<class Ex>
    static detail::executor_vtable const* vtable_for() noexcept
    {
        static detail::executor_vtable const vt{
            [](void const* p) noexcept -> execution_context& {
                return static_cast<Ex const*>(p)->context();
            },
            [](void const* p) noexcept {
                static_cast<Ex const*>(p)->on_work_started();
            },
            [](void const* p) noexcept {
                static_cast<Ex const*>(p)->on_work_finished();
            },
            [](void const* p, work_item&& w) {
                static_cast<Ex const*>(p)->post(std::move(w));
            },
            [](void const* p, coro_chain&& c) -> std::coroutine_handle<> {
                return static_cast<Ex const*>(p)->dispatch(std::move(c));
            },
            [](void const* a, void const* b) noexcept -> bool {
                return *static_cast<Ex const*>(a) == *static_cast<Ex const*>(b);
            }
        };
        return &vt;
    }

public:
    executor_ref() = default;

    template<class Ex>
        requires (!std::same_as<std::decay_t<Ex>, executor_ref>)
    executor_ref(Ex const& ex) noexcept
        : ex_(&ex), vt_(vtable_for<Ex>()) {}

    explicit operator bool() const noexcept { return ex_ != nullptr; }
    execution_context& context() const noexcept { return vt_->context(ex_); }
    void on_work_started() const noexcept { vt_->on_work_started(ex_); }
    void on_work_finished() const noexcept { vt_->on_work_finished(ex_); }
    void post(work_item&& w) const { vt_->post(ex_, std::move(w)); }
    std::coroutine_handle<> dispatch(coro_chain&& c) const
    {
        return vt_->dispatch(ex_, std::move(c));
    }
    bool operator==(executor_ref const& o) const noexcept
    {
        return vt_ == o.vt_ && (!vt_ || vt_->equals(ex_, o.ex_));
    }
};

struct await_context
{
    executor_ref executor;
    std::stop_token stop_token{};
    std::pmr::memory_resource* frame_allocator = nullptr;
    chain_state* chain = nullptr;
};

template<typename T>
concept AwaitSuspendResult =
    std::same_as<T, void> ||
    std::same_as<T, bool> ||
    std::same_as<T, std::coroutine_handle<>> ||
    requires(T h) {
        requires std::same_as<T, std::coroutine_handle<
            std::remove_reference_t<decltype(h.promise())>>>;
    };

template<typename A>
concept ContextAwaitable =
    std::is_object_v<A> &&
    std::move_constructible<A> &&
    requires(A a, std::coroutine_handle<> h, await_context const* env) {
        { a.await_ready() } -> std::same_as<bool>;
        { a.await_suspend(h, env) } -> AwaitSuspendResult;
        a.await_resume();
    };

template<typename T>
concept ContextRunnable =
    ContextAwaitable<T> &&
    requires { typename T::promise_type; } &&
    requires(T& t, T const& ct,
             typename T::promise_type const& cp,
             typename T::promise_type& p) {
        { ct.handle() } noexcept
            -> std::same_as<std::coroutine_handle<typename T::promise_type>>;
        { cp.exception() } noexcept -> std::same_as<std::exception_ptr>;
        { t.release() } noexcept;
        { p.set_continuation(std::coroutine_handle<>{}) } noexcept;
        { p.set_environment(static_cast<await_context const*>(nullptr)) } noexcept;
    };

namespace detail {

inline constexpr std::size_t frame_alignment =
#ifdef __STDCPP_DEFAULT_NEW_ALIGNMENT__
    __STDCPP_DEFAULT_NEW_ALIGNMENT__ > alignof(std::max_align_t)
        ? __STDCPP_DEFAULT_NEW_ALIGNMENT__
        : alignof(std::max_align_t);
#else
    alignof(std::max_align_t);
#endif

template<class A, class P>
struct context_awaiter
{
    A a_;
    P* p_;

    bool await_ready() noexcept { return a_.await_ready(); }

    template<class Promise>
    auto await_suspend(std::coroutine_handle<Promise> h) noexcept
    {
        return a_.await_suspend(h, p_->environment());
    }

    decltype(auto) await_resume()
    {
        set_current_frame_allocator(p_->environment()->frame_allocator);
        return a_.await_resume();
    }
};

template<typename T>
struct task_return_base
{
    std::optional<T> result_;

    template<typename U = T>
        requires std::convertible_to<U, T> && std::constructible_from<T, U>
    void return_value(U&& value) noexcept(std::is_nothrow_constructible_v<T, U>)
    {
        result_.emplace(std::forward<U>(value));
    }

    T&& result() noexcept
    {
        assert(result_.has_value());
        return std::move(*result_);
    }
};

template<>
struct task_return_base<void>
{
    void return_void() noexcept {}
};

} // namespace detail

template<typename Derived>
class context_awaitable_promise_base
{
    await_context const* env_ = nullptr;
    mutable std::coroutine_handle<> cont_{std::noop_coroutine()};

public:
    static void* operator new(std::size_t size)
    {
        if (size > (std::numeric_limits<std::size_t>::max)() -
                sizeof(std::pmr::memory_resource*))
            throw std::bad_alloc();

        auto* mr = get_current_frame_allocator();
        if (!mr)
            mr = std::pmr::get_default_resource();

        auto total = size + sizeof(std::pmr::memory_resource*);
        void* raw = mr->allocate(total, detail::frame_alignment);
        std::memcpy(static_cast<char*>(raw) + size, &mr, sizeof(mr));
        return raw;
    }

    static void operator delete(void* ptr, std::size_t size) noexcept
    {
        if (!ptr)
            return;

        std::pmr::memory_resource* mr = nullptr;
        std::memcpy(&mr, static_cast<char*>(ptr) + size, sizeof(mr));
        auto total = size + sizeof(std::pmr::memory_resource*);
        mr->deallocate(ptr, total, detail::frame_alignment);
    }

    void set_continuation(std::coroutine_handle<> cont) noexcept { cont_ = cont; }
    std::coroutine_handle<> continuation() const noexcept { return cont_; }
    void set_environment(await_context const* env) noexcept { env_ = env; }
    await_context const* environment() const noexcept { return env_; }

    template<ContextAwaitable A>
    auto transform_awaitable(A&& a)
    {
        return detail::context_awaiter<A, Derived>{
            std::forward<A>(a), static_cast<Derived*>(this)};
    }

    template<typename A>
    decltype(auto) await_transform(A&& a)
    {
        return static_cast<Derived*>(this)->transform_awaitable(
            std::forward<A>(a));
    }
};

template<typename T = void>
class [[nodiscard]] task
{
public:
    class promise_type
        : public context_awaitable_promise_base<promise_type>
        , public detail::task_return_base<T>
    {
        friend task;
        std::exception_ptr ep_;

    public:
        std::exception_ptr exception() const noexcept { return ep_; }
        task get_return_object() noexcept
        {
            return task{std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        auto initial_suspend() noexcept
        {
            struct awaiter
            {
                promise_type* p_;
                bool await_ready() const noexcept { return false; }
                void await_suspend(std::coroutine_handle<>) const noexcept {}
                void await_resume() const noexcept
                {
                    set_current_frame_allocator(p_->environment()->frame_allocator);
                }
            };
            return awaiter{this};
        }
        auto final_suspend() noexcept
        {
            struct awaiter
            {
                promise_type* p_;
                bool await_ready() const noexcept { return false; }
                std::coroutine_handle<> await_suspend(
                    std::coroutine_handle<>) const noexcept
                {
                    return p_->continuation();
                }
                void await_resume() const noexcept {}
            };
            return awaiter{this};
        }
        void unhandled_exception() noexcept { ep_ = std::current_exception(); }
    };

private:
    std::coroutine_handle<promise_type> h_;

    explicit task(std::coroutine_handle<promise_type> h) noexcept : h_(h) {}

public:
    task(task const&) = delete;
    task& operator=(task const&) = delete;
    task(task&& o) noexcept : h_(std::exchange(o.h_, nullptr)) {}
    task& operator=(task&& o) noexcept
    {
        if (this != &o)
        {
            auto next = std::exchange(o.h_, nullptr);
            if (h_)
                h_.destroy();
            h_ = next;
        }
        return *this;
    }
    ~task()
    {
        if (h_)
            h_.destroy();
    }

    bool await_ready() const noexcept { return false; }

    decltype(auto) await_resume()
    {
        auto h = std::exchange(h_, nullptr);
        if (h.promise().ep_)
        {
            auto ep = h.promise().ep_;
            h.destroy();
            std::rethrow_exception(ep);
        }
        if constexpr (std::is_void_v<T>)
        {
            h.destroy();
            return;
        }
        else
        {
            T res = std::move(h.promise().result());
            h.destroy();
            return res;
        }
    }

    std::coroutine_handle<> await_suspend(
        std::coroutine_handle<> cont,
        await_context const* env) noexcept
    {
        h_.promise().set_continuation(cont);
        h_.promise().set_environment(env);
        return h_;
    }

    std::coroutine_handle<promise_type> handle() const noexcept { return h_; }
    void release() noexcept { h_ = nullptr; }
};

class recycling_memory_resource final : public std::pmr::memory_resource
{
    struct block
    {
        block* next;
    };

    static constexpr std::size_t k_classes = 6;
    static constexpr std::size_t k_min = 64;
    static constexpr std::size_t k_max = 2048;

    std::array<block*, k_classes> free_{};

    static std::size_t class_index(std::size_t n) noexcept
    {
        std::size_t idx = 0;
        std::size_t sz = k_min;
        while (sz < n && idx + 1 < k_classes)
        {
            sz <<= 1;
            ++idx;
        }
        return idx;
    }

    static std::size_t class_size(std::size_t idx) noexcept
    {
        return k_min << idx;
    }

public:
    ~recycling_memory_resource() override
    {
        for (auto* head : free_)
        {
            while (head)
            {
                auto* next = head->next;
                ::operator delete(head);
                head = next;
            }
        }
    }

protected:
    void* do_allocate(std::size_t bytes, std::size_t align) override
    {
        if (bytes <= k_max && align <= detail::frame_alignment)
        {
            auto idx = class_index(bytes);
            if (free_[idx])
            {
                auto* p = free_[idx];
                free_[idx] = p->next;
                return p;
            }
            return ::operator new(class_size(idx));
        }
        return ::operator new(bytes, std::align_val_t{align});
    }

    void do_deallocate(
        void* p, std::size_t bytes, std::size_t align) override
    {
        if (bytes <= k_max && align <= detail::frame_alignment)
        {
            auto idx = class_index(bytes);
            auto* b = static_cast<block*>(p);
            b->next = free_[idx];
            free_[idx] = b;
            return;
        }
        ::operator delete(p, std::align_val_t{align});
    }

    bool do_is_equal(std::pmr::memory_resource const& o) const noexcept override
    {
        return this == &o;
    }
};

template<class S>
concept ReadStream = requires(S& s, mutable_buffer mb) {
    { s.read_some(mb) } -> ContextAwaitable;
};

class any_read_stream
{
    struct vtable
    {
        void (*destroy_stream)(void*) noexcept;
        void (*construct_op)(void*, void*, mutable_buffer);
        void (*destroy_op)(void*) noexcept;
        bool (*await_ready)(void*);
        std::coroutine_handle<> (*await_suspend)(
            void*, std::coroutine_handle<>, await_context const*);
        results<std::size_t> (*await_resume)(void*);
        void (*release)(void*, void*) noexcept;
    };

    template<ReadStream S>
    struct vtable_for
    {
        using op_t = decltype(
            std::declval<S&>().read_some(std::declval<mutable_buffer>()));

        static constexpr std::size_t align = alignof(op_t) > alignof(void*)
            ? alignof(op_t) : alignof(void*);

        static vtable const value;
    };

    void* stream_ = nullptr;
    vtable const* vt_ = nullptr;
    void* cached_op_ = nullptr;
    bool op_active_ = false;

public:
    any_read_stream() = default;
    any_read_stream(any_read_stream const&) = delete;
    any_read_stream& operator=(any_read_stream const&) = delete;

    template<ReadStream S>
    explicit any_read_stream(S* s)
        : stream_(s)
        , vt_(&vtable_for<S>::value)
        , cached_op_(::operator new(
            sizeof(typename vtable_for<S>::op_t),
            std::align_val_t{vtable_for<S>::align}))
    {
    }

    ~any_read_stream()
    {
        if (op_active_)
            vt_->destroy_op(cached_op_);
        if (cached_op_)
            vt_->release(stream_, cached_op_);
    }

    auto read_some(mutable_buffer mb)
    {
        struct awaitable
        {
            any_read_stream* self_;
            mutable_buffer mb_;
            bool owns_ = false;

            ~awaitable()
            {
                if (owns_)
                {
                    self_->op_active_ = false;
                    self_->vt_->destroy_op(self_->cached_op_);
                }
            }

            awaitable(any_read_stream* self, mutable_buffer mb) noexcept
                : self_(self), mb_(mb) {}
            awaitable(awaitable&& o) noexcept
                : self_(o.self_)
                , mb_(o.mb_)
                , owns_(std::exchange(o.owns_, false)) {}

            bool await_ready()
            {
                self_->vt_->construct_op(self_->stream_, self_->cached_op_, mb_);
                owns_ = true;
                self_->op_active_ = true;
                return self_->vt_->await_ready(self_->cached_op_);
            }

            std::coroutine_handle<> await_suspend(
                std::coroutine_handle<> h, await_context const* env)
            {
                return self_->vt_->await_suspend(self_->cached_op_, h, env);
            }

            results<std::size_t> await_resume()
            {
                owns_ = false;
                self_->op_active_ = false;
                auto r = self_->vt_->await_resume(self_->cached_op_);
                self_->vt_->destroy_op(self_->cached_op_);
                return r;
            }
        };
        return awaitable{this, mb};
    }
};

template<ReadStream S>
any_read_stream::vtable const any_read_stream::vtable_for<S>::value{
    nullptr,
    [](void* s, void* mem, mutable_buffer mb) {
        ::new (mem) op_t(static_cast<S*>(s)->read_some(mb));
    },
    [](void* mem) noexcept {
        static_cast<op_t*>(mem)->~op_t();
    },
    [](void* mem) -> bool {
        return static_cast<op_t*>(mem)->await_ready();
    },
    [](void* mem, std::coroutine_handle<> h, await_context const* env) {
        return static_cast<op_t*>(mem)->await_suspend(h, env);
    },
    [](void* mem) -> results<std::size_t> {
        return static_cast<op_t*>(mem)->await_resume();
    },
    [](void*, void* mem) noexcept {
        ::operator delete(mem, std::align_val_t{align});
    }
};

inline task<results<std::size_t>>
read(any_read_stream& s, mutable_buffer mb)
{
    auto* dst = static_cast<std::byte*>(mb.data());
    std::size_t total = 0;
    std::size_t remain = mb.size();
    while (remain > 0)
    {
        auto [ec, n] = co_await s.read_some(mutable_buffer(dst + total, remain));
        total += n;
        remain -= n;
        if (ec && remain > 0)
            co_return results<std::size_t>{ec, total};
    }
    co_return results<std::size_t>{std::error_code{}, total};
}

class sync_context final : public execution_context
{
public:
    struct executor
    {
        sync_context* ctx_;
        execution_context& context() const noexcept { return *ctx_; }
        void on_work_started() const noexcept {}
        void on_work_finished() const noexcept {}
        void post(work_item&&) const
        {
            throw std::system_error(
                std::make_error_code(std::errc::operation_not_supported));
        }
        std::coroutine_handle<> dispatch(coro_chain&& c) const noexcept
        {
            return c ? c.release_handle() : std::noop_coroutine();
        }
        bool operator==(executor const& o) const noexcept
        {
            return ctx_ == o.ctx_;
        }
    };

    executor get_executor() noexcept { return {this}; }
};

template<class T>
class [[nodiscard]] run_sync_launcher
{
    sync_context& ctx_;
    std::pmr::memory_resource* mr_;
    std::pmr::memory_resource* saved_;

public:
    run_sync_launcher(sync_context& ctx, std::pmr::memory_resource* mr) noexcept
        : ctx_(ctx), mr_(mr), saved_(get_current_frame_allocator())
    {
        set_current_frame_allocator(mr_);
    }

    ~run_sync_launcher() { set_current_frame_allocator(saved_); }
    run_sync_launcher(run_sync_launcher const&) = delete;
    run_sync_launcher& operator=(run_sync_launcher const&) = delete;

    template<ContextRunnable Task>
    auto operator()(Task t) &&
    {
        using R = decltype(std::declval<Task&>().await_resume());
        auto th = t.handle();
        auto& prom = th.promise();
        t.release();

        chain_state cs;
        await_context env{ctx_.get_executor(), {}, mr_, &cs};
        prom.set_continuation(std::noop_coroutine());
        prom.set_environment(&env);
        th.resume();

        struct destroy_guard
        {
            std::coroutine_handle<> h;
            ~destroy_guard() { h.destroy(); }
        } guard{th};

        if (auto ep = prom.exception())
            std::rethrow_exception(ep);
        if constexpr (!std::is_void_v<R>)
            return std::move(prom.result());
    }
};

[[nodiscard]] inline auto
run_sync(std::pmr::memory_resource* mr)
{
    static sync_context ctx;
    return run_sync_launcher<void>(ctx, mr);
}

namespace test {
struct stream
{
    struct side
    {
        std::string buf;
        std::size_t pos = 0;
        std::size_t max_read_size = std::size_t(-1);
        bool eof = false;
    };

    struct state
    {
        side sides[2];
    };

    std::shared_ptr<state> st_;
    int index_ = 0;

    void set_max_read_size(std::size_t n) noexcept
    {
        st_->sides[index_].max_read_size = n;
    }

    void provide(std::string_view sv)
    {
        st_->sides[1 - index_].buf.append(sv);
    }

    void close() noexcept
    {
        st_->sides[1 - index_].eof = true;
    }

    auto read_some(mutable_buffer mb) noexcept
    {
        struct awaitable
        {
            stream* self_;
            mutable_buffer mb_;
            bool await_ready() const noexcept { return true; }
            std::coroutine_handle<> await_suspend(
                std::coroutine_handle<>, await_context const*) noexcept
            {
                return std::noop_coroutine();
            }
            results<std::size_t> await_resume() noexcept
            {
                if (mb_.size() == 0)
                    return {std::error_code{}, 0};
                auto& s = self_->st_->sides[self_->index_];
                auto avail = s.buf.size() - s.pos;
                if (avail == 0)
                    return {cond::eof, 0};
                auto take = std::min({avail, mb_.size(), s.max_read_size});
                std::memcpy(mb_.data(), s.buf.data() + s.pos, take);
                s.pos += take;
                return {std::error_code{}, take};
            }
        };
        return awaitable{this, mb};
    }
};

inline std::pair<stream, stream> make_stream_pair()
{
    auto sp = std::make_shared<stream::state>();
    return {stream{sp, 0}, stream{sp, 1}};
}
} // namespace test

} // namespace capy
} // namespace boost
#endif

namespace capy = boost::capy;

// ============================================================================
// Allocation Audit & Tracking PMR Resource
// ============================================================================

namespace alloc_audit {

inline thread_local bool armed = false;
inline thread_local std::size_t count = 0;

struct scoped_new_audit
{
    bool prev_armed_;
    std::size_t start_count_;

    scoped_new_audit() noexcept
        : prev_armed_(armed)
        , start_count_(count)
    {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        armed = true;
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    ~scoped_new_audit()
    {
        std::atomic_signal_fence(std::memory_order_seq_cst);
        armed = prev_armed_;
        std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    scoped_new_audit(scoped_new_audit const&) = delete;
    scoped_new_audit& operator=(scoped_new_audit const&) = delete;

    std::size_t allocations() const noexcept
    {
        return count - start_count_;
    }
};

class tracking_memory_resource final : public std::pmr::memory_resource
{
    std::pmr::memory_resource* upstream_;

public:
    std::size_t alloc_calls = 0;
    std::size_t dealloc_calls = 0;
    std::size_t outstanding_bytes = 0;

    explicit tracking_memory_resource(std::pmr::memory_resource* upstream) noexcept
        : upstream_(upstream)
    {
    }

protected:
    void* do_allocate(std::size_t bytes, std::size_t align) override
    {
        ++alloc_calls;
        outstanding_bytes += bytes;
        return upstream_->allocate(bytes, align);
    }

    void do_deallocate(
        void* p, std::size_t bytes, std::size_t align) override
    {
        ++dealloc_calls;
        outstanding_bytes -= bytes;
        upstream_->deallocate(p, bytes, align);
    }

    bool do_is_equal(
        std::pmr::memory_resource const& other) const noexcept override
    {
        return this == &other;
    }
};

inline void* alloc_unaligned(std::size_t sz)
{
    if (armed)
        ++count;
    if (sz == 0)
        sz = 1;
    void* p = std::malloc(sz);
    if (!p)
        throw std::bad_alloc();
    return p;
}

inline void* alloc_aligned(std::size_t sz, std::size_t align)
{
    if (armed)
        ++count;
    if (sz == 0)
        sz = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(sz, align);
#else
    if (align < sizeof(void*))
        align = sizeof(void*);
    std::size_t rounded = ((sz + align - 1) / align) * align;
    void* p = std::aligned_alloc(align, rounded);
#endif
    if (!p)
        throw std::bad_alloc();
    return p;
}

} // namespace alloc_audit

void* operator new(std::size_t sz)
{
    return alloc_audit::alloc_unaligned(sz);
}

void* operator new[](std::size_t sz)
{
    return alloc_audit::alloc_unaligned(sz);
}

void* operator new(std::size_t sz, std::nothrow_t const&) noexcept
{
    try { return alloc_audit::alloc_unaligned(sz); }
    catch (...) { return nullptr; }
}

void* operator new[](std::size_t sz, std::nothrow_t const&) noexcept
{
    try { return alloc_audit::alloc_unaligned(sz); }
    catch (...) { return nullptr; }
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::nothrow_t const&) noexcept { std::free(p); }
void operator delete[](void* p, std::nothrow_t const&) noexcept { std::free(p); }

void* operator new(std::size_t sz, std::align_val_t al)
{
    return alloc_audit::alloc_aligned(sz, static_cast<std::size_t>(al));
}

void* operator new[](std::size_t sz, std::align_val_t al)
{
    return alloc_audit::alloc_aligned(sz, static_cast<std::size_t>(al));
}

void* operator new(
    std::size_t sz, std::align_val_t al, std::nothrow_t const&) noexcept
{
    try { return alloc_audit::alloc_aligned(sz, static_cast<std::size_t>(al)); }
    catch (...) { return nullptr; }
}

void* operator new[](
    std::size_t sz, std::align_val_t al, std::nothrow_t const&) noexcept
{
    try { return alloc_audit::alloc_aligned(sz, static_cast<std::size_t>(al)); }
    catch (...) { return nullptr; }
}

inline void free_aligned(void* p) noexcept
{
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::align_val_t, std::nothrow_t const&) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t, std::nothrow_t const&) noexcept { free_aligned(p); }

// ============================================================================
// Shared Framing and Protocol Payload Helpers (Sections 3 and 4)
// ============================================================================

namespace wire {

inline void append_be_u32(std::vector<std::byte>& out, std::uint32_t v)
{
    out.push_back(static_cast<std::byte>((v >> 24) & 0xff));
    out.push_back(static_cast<std::byte>((v >> 16) & 0xff));
    out.push_back(static_cast<std::byte>((v >> 8) & 0xff));
    out.push_back(static_cast<std::byte>(v & 0xff));
}

inline std::uint32_t decode_be_u32(std::array<std::byte, 4> const& hdr) noexcept
{
    return (static_cast<std::uint32_t>(hdr[0]) << 24) |
           (static_cast<std::uint32_t>(hdr[1]) << 16) |
           (static_cast<std::uint32_t>(hdr[2]) << 8) |
           static_cast<std::uint32_t>(hdr[3]);
}

inline std::vector<std::byte> make_framed_bytes(std::string_view payload)
{
    std::vector<std::byte> wire_buf;
    append_be_u32(wire_buf, static_cast<std::uint32_t>(payload.size()));
    for (char ch : payload)
        wire_buf.push_back(static_cast<std::byte>(ch));
    return wire_buf;
}

struct response
{
    std::string body;
};

struct resource
{
    int status = 0;
    std::string tag;
};

inline response parse_response(std::vector<std::byte> f)
{
    std::string s;
    s.reserve(f.size());
    for (std::byte b : f)
        s.push_back(static_cast<char>(b));
    return response{std::move(s)};
}

inline resource decode_resource(response r)
{
    if (r.body.empty())
        return resource{204, ""};
    if (r.body.starts_with("ok:"))
        return resource{200, r.body.substr(3)};
    return resource{500, std::move(r.body)};
}

} // namespace wire

// ============================================================================
// Section 3: Pure Senders Turn Sequential I/O Into Nested Closures
// ============================================================================

namespace sec_3 {

using wire::decode_be_u32;

struct tcp_socket
{
    std::vector<std::byte> data;
    std::size_t pos = 0;
    std::size_t max_chunk = 2;

    std::size_t read_chunk_into(std::span<std::byte> out) noexcept
    {
        auto avail = data.size() - pos;
        if (avail == 0)
            return 0;
        auto take = std::min({avail, out.size(), max_chunk});
        std::memcpy(out.data(), data.data() + pos, take);
        pos += take;
        return take;
    }
};

struct read_exact_sender
{
    using sender_concept = std::execution::sender_tag;
    using completion_signatures = std::execution::completion_signatures<
        std::execution::set_value_t(),
        std::execution::set_error_t(std::error_code),
        std::execution::set_stopped_t()>;

    tcp_socket* sock;
    std::span<std::byte> buf;

    template<class R>
    struct op
    {
        using operation_state_concept = std::execution::operation_state_tag;
        tcp_socket* sock;
        std::span<std::byte> buf;
        R rcvr;

        void start() & noexcept
        {
            std::size_t total = 0;
            while (total < buf.size())
            {
                auto n = sock->read_chunk_into(buf.subspan(total));
                if (n == 0)
                {
                    std::execution::set_error(
                        std::move(rcvr),
                        std::make_error_code(std::errc::connection_reset));
                    return;
                }
                total += n;
            }
            std::execution::set_value(std::move(rcvr));
        }
    };

    template<class R>
    op<R> connect(R r) const noexcept
    {
        return {sock, buf, std::move(r)};
    }
};

inline auto async_read_exact(tcp_socket& s, std::span<std::byte> buf) noexcept
{
    return read_exact_sender{&s, buf};
}

// Verbatim code block from Section 3 of P4045R0:
namespace ex = std::execution;

auto read_frame(tcp_socket& s)
{
    return ex::just(std::array<std::byte, 4>{})
        | ex::let_value([&s](std::array<std::byte, 4>& hdr) {
            return async_read_exact(s, std::span(hdr))
                | ex::let_value([&s, &hdr]() {
                    auto const n = decode_be_u32(hdr);
                    return ex::just(std::vector<std::byte>(n))
                        | ex::let_value([&s](std::vector<std::byte>& buf) {
                            return async_read_exact(s, std::span(buf))
                                | ex::then([&buf]() {
                                    return std::move(buf);
                                });
                        });
                });
        });
}

void verify()
{
    // 1. Valid multi-chunk frame read
    {
        tcp_socket sock{wire::make_framed_bytes("hello-sender"), 0, 3};
        auto [frame] = std::this_thread::sync_wait(read_frame(sock)).value();
        auto r = wire::parse_response(std::move(frame));
        assert(r.body == "hello-sender");
        assert(sock.pos == sock.data.size());
    }

    // 2. Empty zero-length frame at zero payload allocations
    {
        tcp_socket sock{wire::make_framed_bytes(""), 0, 1};
        alloc_audit::scoped_new_audit audit;
        auto [frame] = std::this_thread::sync_wait(read_frame(sock)).value();
        assert(frame.empty());
        // Operation state builds nested closures without heap allocations;
        // sync_wait itself runs on a run_loop with zero heap allocations.
        assert(audit.allocations() == 0);
    }

    // 3. Truncated payload propagates error via set_error
    {
        tcp_socket sock{wire::make_framed_bytes("abcd"), 0, 2};
        sock.data.pop_back();
        bool caught = false;
        try
        {
            (void)std::this_thread::sync_wait(read_frame(sock));
        }
        catch (std::system_error const& e)
        {
            caught = (e.code() == std::errc::connection_reset);
        }
        assert(caught);
    }
}

} // namespace sec_3

// ============================================================================
// Section 4, Listing A: std::execution::task<T, custom_env> 5-Layer Stack
// ============================================================================

namespace sec_4_a {

namespace ex = std::execution;
using wire::decode_resource;
using wire::parse_response;
using wire::resource;
using wire::response;

#if defined(__cpp_lib_senders)
struct any_read_sender_stream
{
    virtual ~any_read_sender_stream() = default;
    virtual ex::task<std::size_t> read_some_task(std::span<std::byte> out) = 0;
};
#else
using read_some_sender = exec::any_sender<
    exec::any_receiver<
        ex::completion_signatures<
            ex::set_value_t(std::error_code, std::size_t),
            ex::set_error_t(std::exception_ptr),
            ex::set_stopped_t()>>>;

class any_read_sender_stream
{
    struct vtable
    {
        read_some_sender (*read_some)(void*, std::span<std::byte>);
    };

    void* obj_ = nullptr;
    vtable const* vt_ = nullptr;

public:
    template<class S>
    explicit any_read_sender_stream(S& s) noexcept
        : obj_(&s)
        , vt_([]() -> vtable const* {
            static constexpr vtable vt{
                [](void* p, std::span<std::byte> b) -> read_some_sender {
                    return static_cast<S*>(p)->read_some(b);
                }
            };
            return &vt;
        }())
    {
    }

    read_some_sender read_some(std::span<std::byte> b)
    {
        return vt_->read_some(obj_, b);
    }
};

struct mock_sender_stream
{
    std::vector<std::byte> data;
    std::size_t pos = 0;
    std::size_t max_chunk = 3;

    struct read_sender
    {
        using sender_concept = ex::sender_tag;
        using completion_signatures = ex::completion_signatures<
            ex::set_value_t(std::error_code, std::size_t),
            ex::set_error_t(std::exception_ptr),
            ex::set_stopped_t()>;

        mock_sender_stream* self;
        std::span<std::byte> buf;

        template<class R>
        struct op
        {
            using operation_state_concept = ex::operation_state_tag;
            mock_sender_stream* self;
            std::span<std::byte> buf;
            R rcvr;

            void start() & noexcept
            {
                if (buf.empty())
                {
                    ex::set_value(std::move(rcvr), std::error_code{}, std::size_t{0});
                    return;
                }
                auto avail = self->data.size() - self->pos;
                if (avail == 0)
                {
                    ex::set_value(
                        std::move(rcvr),
                        std::make_error_code(std::errc::connection_reset),
                        std::size_t{0});
                    return;
                }
                auto take = std::min({avail, buf.size(), self->max_chunk});
                std::memcpy(buf.data(), self->data.data() + self->pos, take);
                self->pos += take;
                ex::set_value(std::move(rcvr), std::error_code{}, take);
            }
        };

        template<class R>
        op<R> connect(R r) const noexcept
        {
            return {self, buf, std::move(r)};
        }
    };

    read_sender read_some(std::span<std::byte> b) noexcept
    {
        return {this, b};
    }
};
#endif

// Verbatim Listing A from Section 4 of P4045R0:
// A. C++26 std::execution::task across a 5-layer stack
using pmr_alloc = std::pmr::polymorphic_allocator<std::byte>;

struct custom_env {
    using allocator_type       = pmr_alloc;
    using start_scheduler_type = ex::inline_scheduler;
};

ex::task<void, custom_env>
read_chunk(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s, std::span<std::byte> b);

ex::task<std::uint32_t, custom_env>
read_header(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s);

ex::task<std::vector<std::byte>, custom_env>
read_frame(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s)
{
    auto const n = co_await read_header(std::allocator_arg, alloc, s);
    std::vector<std::byte> buf(n);
    co_await read_chunk(std::allocator_arg, alloc, s, buf);
    co_return buf;
}

ex::task<response, custom_env>
read_response(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s)
{
    auto f = co_await read_frame(std::allocator_arg, alloc, s);
    co_return parse_response(std::move(f));
}

ex::task<resource, custom_env>
fetch_resource(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s)
{
    auto r = co_await read_response(std::allocator_arg, alloc, s);
    co_return decode_resource(std::move(r));
}

// Separate definitions of the leaf layers (read_chunk and read_header):
ex::task<void, custom_env>
read_chunk(
    std::allocator_arg_t, pmr_alloc,
    any_read_sender_stream& s, std::span<std::byte> b)
{
    std::size_t total = 0;
    while (total < b.size())
    {
#if defined(__cpp_lib_senders)
        auto n = co_await s.read_some_task(b.subspan(total));
        if (n == 0)
            throw std::system_error(
                std::make_error_code(std::errc::connection_reset));
#else
        auto [ec, n] = co_await s.read_some(b.subspan(total));
        if (ec)
            throw std::system_error(ec);
#endif
        total += n;
    }
}

ex::task<std::uint32_t, custom_env>
read_header(
    std::allocator_arg_t, pmr_alloc alloc,
    any_read_sender_stream& s)
{
    std::array<std::byte, 4> hdr{};
    co_await read_chunk(std::allocator_arg, alloc, s, hdr);
    co_return wire::decode_be_u32(hdr);
}

// Compile-time checks proving Environment parameter splits public task types:
static_assert(!std::same_as<ex::task<int>, ex::task<int, custom_env>>);
static_assert(!std::convertible_to<ex::task<int, custom_env>, ex::task<int>>);
static_assert(!std::convertible_to<ex::task<int>, ex::task<int, custom_env>>);

void verify()
{
#if !defined(__cpp_lib_senders)
    // 1. Full 5-layer stack decodes payload and allocates every frame from PMR
    {
        mock_sender_stream raw{wire::make_framed_bytes("ok:sender-task"), 0, 2};
        any_read_sender_stream stream{raw};

        std::array<std::byte, 8192> stack_buf{};
        std::pmr::monotonic_buffer_resource mono(
            stack_buf.data(), stack_buf.size(), std::pmr::null_memory_resource());
        alloc_audit::tracking_memory_resource tracker(&mono);
        pmr_alloc alloc(&tracker);

        auto [res] = std::this_thread::sync_wait(
            ex::write_env(
                fetch_resource(std::allocator_arg, alloc, stream),
                ex::prop{std::get_allocator, alloc})).value();

        assert(res.status == 200 && res.tag == "sender-task");
        // All 6 coroutine calls (fetch_resource -> read_response -> read_frame
        // -> read_header + 2x read_chunk) allocated from tracker and freed cleanly.
        assert(tracker.alloc_calls == 6);
        assert(tracker.dealloc_calls == 6);
        assert(tracker.outstanding_bytes == 0);
    }

    // 2. Zero-byte payload proves zero global ::operator new calls for frames
    {
        mock_sender_stream raw{wire::make_framed_bytes(""), 0, 2};
        any_read_sender_stream stream{raw};

        std::array<std::byte, 8192> stack_buf{};
        std::pmr::monotonic_buffer_resource mono(
            stack_buf.data(), stack_buf.size(), std::pmr::null_memory_resource());
        alloc_audit::tracking_memory_resource tracker(&mono);
        pmr_alloc alloc(&tracker);

        alloc_audit::scoped_new_audit audit;
        auto [res] = std::this_thread::sync_wait(
            ex::write_env(
                fetch_resource(std::allocator_arg, alloc, stream),
                ex::prop{std::get_allocator, alloc})).value();

        assert(res.status == 204 && res.tag.empty());
        assert(audit.allocations() == 0);
        assert(tracker.alloc_calls == 6);
        assert(tracker.outstanding_bytes == 0);
    }
#endif
}

} // namespace sec_4_a

// ============================================================================
// Section 4, Listing B: boost::capy::task<T> 5-Layer Stack
// ============================================================================

namespace sec_4_b {

using wire::decode_resource;
using wire::parse_response;
using wire::resource;
using wire::response;

// Verbatim Listing B from Section 4 of P4045R0:
// B. C++20 boost::capy::task across the same 5-layer stack
inline void safe_resume(std::coroutine_handle<> h) noexcept
{
    auto* saved = capy::get_current_frame_allocator();
    h.resume();
    capy::set_current_frame_allocator(saved);
}

capy::task<void>
read_chunk(capy::any_read_stream& s, capy::mutable_buffer b);

capy::task<std::uint32_t>
read_header(capy::any_read_stream& s);

capy::task<std::vector<std::byte>>
read_frame(capy::any_read_stream& s)
{
    auto const n = co_await read_header(s);
    std::vector<std::byte> buf(n);
    co_await read_chunk(s, capy::make_buffer(buf));
    co_return buf;
}

capy::task<response>
read_response(capy::any_read_stream& s)
{
    co_return parse_response(co_await read_frame(s));
}

capy::task<resource>
fetch_resource(capy::any_read_stream& s)
{
    co_return decode_resource(co_await read_response(s));
}

// Separate definitions of the leaf layers (read_chunk and read_header):
capy::task<void>
read_chunk(capy::any_read_stream& s, capy::mutable_buffer b)
{
    auto [ec, n] = co_await capy::read(s, b);
    (void)n;
    if (ec)
        throw std::system_error(ec);
}

capy::task<std::uint32_t>
read_header(capy::any_read_stream& s)
{
    std::array<std::byte, 4> hdr{};
    co_await read_chunk(s, capy::make_buffer(hdr));
    co_return wire::decode_be_u32(hdr);
}

static_assert(sizeof(capy::task<int>) == sizeof(void*));
static_assert(sizeof(capy::task<resource>) == sizeof(void*));

inline std::string bytes_to_string(std::vector<std::byte> const& v)
{
    std::string out;
    out.reserve(v.size());
    for (std::byte b : v)
        out.push_back(static_cast<char>(b));
    return out;
}

void verify()
{
    // 1. Full 5-layer stack with stack PMR arena and zero allocator parameters
    {
        auto [s1, s2] = capy::test::make_stream_pair();
        s1.set_max_read_size(2);
        s2.provide(bytes_to_string(wire::make_framed_bytes("ok:capy-task")));
        s2.close();

        capy::any_read_stream stream(&s1);

        std::array<std::byte, 8192> stack_buf{};
        std::pmr::monotonic_buffer_resource mono(
            stack_buf.data(), stack_buf.size(), std::pmr::null_memory_resource());
        alloc_audit::tracking_memory_resource tracker(&mono);

        auto res = capy::run_sync(&tracker)(fetch_resource(stream));

        assert(res.status == 200 && res.tag == "capy-task");
        // Any non-elided frames come from tracker (0..6 depending on HALO)
        // and every allocated frame frees cleanly back to tracker.
        assert(tracker.alloc_calls == tracker.dealloc_calls);
        assert(tracker.outstanding_bytes == 0);
    }

    // 2. Zero global ::operator new calls for frames in stack-PMR and warmed pool runs
    {
        std::array<std::byte, 8192> stack_buf{};
        std::pmr::monotonic_buffer_resource mono(
            stack_buf.data(), stack_buf.size(), std::pmr::null_memory_resource());
        alloc_audit::tracking_memory_resource tracker(&mono);

        auto [s1, s2] = capy::test::make_stream_pair();
        s1.set_max_read_size(1);
        s2.provide(bytes_to_string(wire::make_framed_bytes("")));
        s2.close();
        capy::any_read_stream stream(&s1);

        alloc_audit::scoped_new_audit audit;
        auto res = capy::run_sync(&tracker)(fetch_resource(stream));

        assert(res.status == 204 && res.tag.empty());
        assert(audit.allocations() == 0);
        assert(tracker.outstanding_bytes == 0);
    }

    // 3. Warmed recycling pool reuses every frame up to 2048 bytes at 0 allocs
    {
        capy::recycling_memory_resource pool;
        auto empty_wire = bytes_to_string(wire::make_framed_bytes(""));

        auto run_frame = [&](capy::any_read_stream& st) {
            return capy::run_sync(&pool)(read_frame(st));
        };

        // Warm read_frame -> read_header -> read_chunk -> capy::read frames
        {
            auto [s1, s2] = capy::test::make_stream_pair();
            s2.provide(empty_wire);
            s2.close();
            capy::any_read_stream stream(&s1);
            auto f = run_frame(stream);
            assert(f.empty());
        }

        // Steady-state call reuses pooled frames with 0 global ::operator new
        {
            auto [s1, s2] = capy::test::make_stream_pair();
            s2.provide(empty_wire);
            s2.close();
            capy::any_read_stream stream(&s1);

            alloc_audit::scoped_new_audit audit;
            auto f = run_frame(stream);
            assert(f.empty());
            assert(audit.allocations() == 0);
        }

        // Full 5-layer fetch_resource stack (MSVC frames > 2048B exceed pool max)
        {
            auto [s1, s2] = capy::test::make_stream_pair();
            s2.provide(empty_wire);
            s2.close();
            capy::any_read_stream stream(&s1);
            auto r = capy::run_sync(&pool)(fetch_resource(stream));
            assert(r.status == 204);
        }
        {
            auto [s1, s2] = capy::test::make_stream_pair();
            s2.provide(empty_wire);
            s2.close();
            capy::any_read_stream stream(&s1);

            alloc_audit::scoped_new_audit audit;
            auto r = capy::run_sync(&pool)(fetch_resource(stream));
            assert(r.status == 204);
#if !defined(_MSC_VER) || defined(__clang__)
            assert(audit.allocations() == 0);
#else
            assert(audit.allocations() <= 1);
#endif
        }
    }
}

} // namespace sec_4_b

// ============================================================================
// Section 5 & Section 6: TLS safe_resume, HALO Virtual Boundary, Sender Bridge
// ============================================================================

namespace sec_5_6 {

// 1. Section 6.1: unguarded resume() leaks TLS slot while safe_resume restores it
struct leak_coro
{
    struct promise_type
    {
        std::pmr::memory_resource* inner_mr = nullptr;

        leak_coro get_return_object() noexcept
        {
            return {std::coroutine_handle<promise_type>::from_promise(*this)};
        }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() noexcept {}
        void unhandled_exception() noexcept { std::terminate(); }
    };

    std::coroutine_handle<promise_type> h;
    ~leak_coro() { if (h) h.destroy(); }
};

inline leak_coro set_inner_allocator(std::pmr::memory_resource* mr)
{
    capy::set_current_frame_allocator(mr);
    co_return;
}

// 2. Section 6.2: virtual boundary blocks HALO across translation units
struct kv_reader
{
    virtual ~kv_reader() = default;
    virtual std::execution::task<int> read_std_task() = 0;
    virtual capy::task<int> read_capy_task() = 0;
};

struct mock_kv final : kv_reader
{
    P4045_NOINLINE std::execution::task<int> read_std_task() override
    {
        co_return 7;
    }

    P4045_NOINLINE capy::task<int> read_capy_task() override
    {
        co_return 7;
    }
};

P4045_NOINLINE int invoke_std_through_vtable(kv_reader& kv)
{
    auto [v] = std::this_thread::sync_wait(kv.read_std_task()).value();
    return v;
}

P4045_NOINLINE int invoke_capy_through_vtable(
    kv_reader& kv, std::pmr::memory_resource* mr)
{
    return capy::run_sync(mr)(kv.read_capy_task());
}

void verify()
{
    // A. Raw resume() leaks inner TLS slot; safe_resume restores caller slot
    {
        std::pmr::monotonic_buffer_resource outer_arena;
        std::pmr::monotonic_buffer_resource inner_arena;

        capy::set_current_frame_allocator(&outer_arena);
        {
            auto c = set_inner_allocator(&inner_arena);
            c.h.resume(); // unguarded raw resume leaks &inner_arena onto thread
            assert(capy::get_current_frame_allocator() == &inner_arena);
        }

        capy::set_current_frame_allocator(&outer_arena);
        {
            auto c = set_inner_allocator(&inner_arena);
            sec_4_b::safe_resume(c.h); // restores &outer_arena
            assert(capy::get_current_frame_allocator() == &outer_arena);
        }
        capy::set_current_frame_allocator(nullptr);
    }

    // B. Footer operator delete remains memory-safe after TLS changes
    {
        std::array<std::byte, 4096> arena_buf{};
        std::pmr::monotonic_buffer_resource mono(
            arena_buf.data(), arena_buf.size(), std::pmr::null_memory_resource());
        alloc_audit::tracking_memory_resource tracker(&mono);

        capy::set_current_frame_allocator(&tracker);
        auto t = []() -> capy::task<int> { co_return 19; }();
        assert(tracker.alloc_calls == 1 && tracker.outstanding_bytes > 0);

        // Switch TLS before frame destruction; footer still deallocates to tracker
        capy::set_current_frame_allocator(nullptr);
        assert(capy::run_sync(std::pmr::new_delete_resource())(std::move(t)) == 19);
        assert(tracker.dealloc_calls == 1 && tracker.outstanding_bytes == 0);
    }

    // C. Separate virtual call blocks HALO: default ex::task allocates globally,
    //    while single-parameter capy::task reuses the caller's PMR pool.
    {
        mock_kv kv;
        {
            alloc_audit::scoped_new_audit audit;
            assert(invoke_std_through_vtable(kv) == 7);
            assert(audit.allocations() >= 1);
        }
        {
            std::array<std::byte, 4096> arena_buf{};
            std::pmr::monotonic_buffer_resource mono(
                arena_buf.data(), arena_buf.size(), std::pmr::null_memory_resource());
            alloc_audit::tracking_memory_resource tracker(&mono);

            alloc_audit::scoped_new_audit audit;
            assert(invoke_capy_through_vtable(kv, &tracker) == 7);
            assert(audit.allocations() == 0);
            assert(tracker.alloc_calls == 1 && tracker.outstanding_bytes == 0);
        }
    }
}

} // namespace sec_5_6

int main()
{
    sec_3::verify();
    sec_4_a::verify();
    sec_4_b::verify();
    sec_5_6::verify();
    std::printf("P4045R0 verification suite: ALL TESTS PASSED (%s).\n",
        P4045_CAPY_MODE);
    return 0;
}
