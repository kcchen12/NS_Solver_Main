// Research harness only. Build with AMGCL headers and an OpenMP C++ compiler.
#define AMGCL_NO_BOOST
#include <algorithm>
#include <tuple>
#include <vector>
#include <omp.h>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/solver/cg.hpp>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

using Backend = amgcl::backend::builtin<double>;
using Solver = amgcl::make_solver<
    amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation,
               amgcl::relaxation::damped_jacobi>,
    amgcl::solver::cg<Backend>>;

struct ThreadScope {
    int previous = omp_get_max_threads();
    explicit ThreadScope(int threads) { omp_set_num_threads(threads); }
    ~ThreadScope() { omp_set_num_threads(previous); }
};

struct State {
    Solver solver;
    std::vector<double> b, x;
    int threads;

    State(int n, int threads, const std::tuple<int, std::vector<int>,
          std::vector<int>, std::vector<double>>& matrix, double tolerance)
        : solver(matrix, parameters(tolerance)), b(n), x(n), threads(threads) {}

    static Solver::params parameters(double tolerance) {
        Solver::params p;
        p.solver.tol = tolerance;
        p.solver.maxiter = 500;
        p.precond.relax.damping = 0.72f;
        p.precond.npre = 2;
        p.precond.npost = 2;
        return p;
    }
};

EXPORT void* mg_create(int n, const int* rows, const int* cols, const double* values,
                       int threads, double tolerance) {
    try {
        ThreadScope team(threads);
        auto matrix = std::make_tuple(n, std::vector<int>(rows, rows + n + 1),
                                      std::vector<int>(cols, cols + rows[n]),
                                      std::vector<double>(values, values + rows[n]));
        return new State(n, threads, matrix, tolerance);
    } catch (...) {
        return nullptr;
    }
}

EXPORT int mg_solve(void* handle, const double* rhs, double* x, double* residual) {
    try {
        auto& state = *static_cast<State*>(handle);
        ThreadScope team(state.threads);
        std::copy_n(rhs, state.b.size(), state.b.begin());
        std::copy_n(x, state.x.size(), state.x.begin());
        const auto result = state.solver(state.b, state.x);
        std::copy(state.x.begin(), state.x.end(), x);
        *residual = std::get<1>(result);
        return static_cast<int>(std::get<0>(result));
    } catch (...) {
        return -1;
    }
}

EXPORT void mg_free(void* handle) {
    delete static_cast<State*>(handle);
}
