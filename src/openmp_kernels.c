#include <float.h>
#include <math.h>
#include <stddef.h>
#include <omp.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* Short loops stay on the calling thread. Every team keeps its own inputs. */
static int use_parallel(int nx, int ny, int threads)
{
    return threads > 1 && (ptrdiff_t)nx * ny >= 16384;
}

EXPORT int ns_team_size(int threads)
{
    int actual = 1;
    omp_set_dynamic(0);
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        actual = omp_get_num_threads();
    }
    return actual;
}

static double ghost(double value, int mode, double freestream)
{
    if (mode == 1)
        return -value;
    if (mode == 2)
        return 2.0 * freestream - value;
    return value;
}

static double average(double a, double b)
{
    return 0.5 * (a + b);
}

static double second_derivative(double a, double b, double c, double hm, double hp)
{
    return 2.0 * (a / (hm * (hm + hp)) - b / (hm * hp) + c / (hp * (hm + hp)));
}

static double rk_value(int stage, double base, double current, double rhs, double dt)
{
    if (stage == 0)
        return base + dt * rhs;
    if (stage == 1)
        return 0.75 * base + 0.25 * (current + dt * rhs);
    return (1.0 / 3.0) * base + (2.0 / 3.0) * (current + dt * rhs);
}

/* The stage inputs remain read-only across both staggered stencils. */
EXPORT void ns_momentum_stage(
    int nx, int ny, int threads, int stage, double dt, double nu,
    const double *u, const double *v, const double *base_u, const double *base_v,
    double *next_u, double *next_v, const double *dx, const double *dy,
    const double *dxc, const double *dyc, const double *gx, const double *gy,
    int left, int right, int bottom, int top, double u_inf, double v_inf)
{
    int i;
    const ptrdiff_t nv = (ptrdiff_t)ny + 1;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads))
    for (i = 0; i <= nx; ++i) {
        const ptrdiff_t ur = (ptrdiff_t)i * ny;
        const ptrdiff_t vr = (ptrdiff_t)i * nv;
        int j;
        for (j = 0; j < ny; ++j) {
            const ptrdiff_t k = ur + j;
            if (i == 0 || i == nx) {
                next_u[k] = base_u[k];
                continue;
            }
            const double west = u[k - ny], east = u[k + ny], center = u[k];
            const double south = j == 0 ? ghost(center, bottom, u_inf) : u[k - 1];
            const double north = j == ny - 1 ? ghost(center, top, u_inf) : u[k + 1];
            const double ue = average(center, east), uw = average(west, center);
            const double vs = average(v[vr - nv + j], v[vr + j]);
            const double vn = average(v[vr - nv + j + 1], v[vr + j + 1]);
            const double advection = -((ue * ue - uw * uw) / dxc[i - 1]
                                    + (vn * average(center, north) - vs * average(south, center)) / dy[j]);
            const double diffusion = second_derivative(west, center, east, dx[i - 1], dx[i])
                                   + second_derivative(south, center, north, gy[j], gy[j + 1]);
            next_u[k] = rk_value(stage, base_u[k], center, advection + nu * diffusion, dt);
        }
        if (i == nx)
            continue;
        next_v[vr] = base_v[vr];
        next_v[vr + ny] = base_v[vr + ny];
        for (j = 1; j < ny; ++j) {
            const ptrdiff_t k = vr + j;
            const double south = v[k - 1], north = v[k + 1], center = v[k];
            const double west = i == 0 ? ghost(center, left, v_inf) : v[k - nv];
            const double east = i == nx - 1 ? ghost(center, right, v_inf) : v[k + nv];
            const double vn = average(center, north), vs = average(south, center);
            const double uw = average(u[ur + j - 1], u[ur + j]);
            const double ue = average(u[ur + ny + j - 1], u[ur + ny + j]);
            const double advection = -((ue * average(center, east) - uw * average(west, center)) / dx[i]
                                    + (vn * vn - vs * vs) / dyc[j - 1]);
            const double diffusion = second_derivative(south, center, north, dy[j - 1], dy[j])
                                   + second_derivative(west, center, east, gx[i], gx[i + 1]);
            next_v[k] = rk_value(stage, base_v[k], center, advection + nu * diffusion, dt);
        }
    }
}

EXPORT void ns_pressure_rhs(int nx, int ny, int threads, double dt, const double *u,
                            const double *v, const double *dx, const double *dy, double *rhs)
{
    int i;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads))
    for (i = 0; i < nx; ++i) {
        const ptrdiff_t ur = (ptrdiff_t)i * ny;
        const ptrdiff_t vr = (ptrdiff_t)i * (ny + 1);
        int j;
        for (j = 0; j < ny; ++j) {
            rhs[(ptrdiff_t)j * nx + i] = ((u[ur + ny + j] - u[ur + j]) / dx[i]
                                      + (v[vr + j + 1] - v[vr + j]) / dy[j]) / dt;
        }
    }
}

/* Phi uses the Poisson solver's Fortran order, while p uses C order. */
EXPORT void ns_correct(int nx, int ny, int threads, double dt, double *u, double *v,
                       const double *phi, const double *dxc, const double *dyc, double *p)
{
    int i;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads))
    for (i = 0; i < nx; ++i) {
        const ptrdiff_t ur = (ptrdiff_t)i * ny;
        const ptrdiff_t vr = (ptrdiff_t)i * (ny + 1);
        int j;
        for (j = 0; j < ny; ++j) {
            const ptrdiff_t k = (ptrdiff_t)j * nx + i;
            p[ur + j] = phi[k];
            if (i > 0)
                u[ur + j] -= dt * (phi[k] - phi[k - 1]) / dxc[i - 1];
            if (j > 0)
                v[vr + j] -= dt * (phi[k] - phi[k - nx]) / dyc[j - 1];
        }
    }
}

/* Exactly one output is supplied. x and y are the 1-D MAC coordinates. */
EXPORT void ns_circle(int nx, int ny, int threads, const double *x, const double *y,
                      double cx, double cy, double radius, double width,
                      unsigned char *mask, double *weight)
{
    int i;
    const double radius_squared = radius * radius;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads))
    for (i = 0; i < nx; ++i) {
        const double dx = x[i] - cx;
        int j;
        for (j = 0; j < ny; ++j) {
            const ptrdiff_t k = (ptrdiff_t)i * ny + j;
            const double dy = y[j] - cy;
            const double distance_squared = dx * dx + dy * dy;
            if (mask) {
                mask[k] = distance_squared <= radius_squared;
            } else {
                const double w = 0.5 + (radius - sqrt(distance_squared)) / width;
                weight[k] = w < 0.0 ? 0.0 : (w > 1.0 ? 1.0 : w);
            }
        }
    }
}

/* Body velocity, measure, and moment-arm inputs may broadcast over either axis. */
EXPORT void ns_integrate_force(
    int nx, int ny, int threads, const double *velocity, const double *weight,
    const double *target, ptrdiff_t ti, ptrdiff_t tj,
    const double *measure, ptrdiff_t mi, ptrdiff_t mj,
    const double *arm, ptrdiff_t ai, ptrdiff_t aj, double *result)
{
    double total = 0.0, moment = 0.0;
    int i;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads)) reduction(+:total,moment)
    for (i = 0; i < nx; ++i) {
        int j;
        for (j = 0; j < ny; ++j) {
            const ptrdiff_t k = (ptrdiff_t)i * ny + j;
            const double force = (velocity[k] - target[i * ti + j * tj])
                               * measure[i * mi + j * mj] * weight[k];
            total += force;
            if (arm)
                moment += arm[i * ai + j * aj] * force;
        }
    }
    result[0] = total;
    result[1] = moment;
}

EXPORT void ns_apply_target(int nx, int ny, int threads, double dt, double *velocity,
                            const double *target, const double *weight,
                            const unsigned char *mask, double *forcing)
{
    int i;
#pragma omp parallel for schedule(static) num_threads(threads) if(use_parallel(nx, ny, threads))
    for (i = 0; i < nx; ++i) {
        int j;
        for (j = 0; j < ny; ++j) {
            const ptrdiff_t k = (ptrdiff_t)i * ny + j;
            if (mask[k]) {
                const double increment = weight[k] * (target[k] - velocity[k]);
                if (forcing)
                    forcing[k] = dt > 0.0 ? increment / dt : 0.0;
                velocity[k] += increment;
            } else if (forcing) {
                forcing[k] = 0.0;
            }
        }
    }
}
