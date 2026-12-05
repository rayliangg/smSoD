#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include <cuda_runtime.h>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>

#include "gpu_mpm.h"

// size of the per-thread hist; a pair where both groups have more values
// than this is counted without it
static const int kMaxKinds = 512;

// called once for every pair (a, b) on the gpu
struct PairCount {
    const int* codes;   // codes[g * N + i] : 0 .. kinds[g] - 1
    const int* order;   // order[g * N + .] : individuals of group g sorted by code
    const int* kinds;
    int N;

    PairCount(const int* c, const int* o, const int* k, int n)
        : codes(c), order(o), kinds(k), N(n) {}

    __host__ __device__
    double operator()(int ga, int gb) const {
        // the sum is the same with a and b swapped, so count the values of
        // the group with fewer values (b) inside the runs of the other (a)
        if (kinds[ga] < kinds[gb]) { int t = ga; ga = gb; gb = t; }
        const int* a = codes + (std::size_t)ga * N;
        const int* b = codes + (std::size_t)gb * N;
        const int* oa = order + (std::size_t)ga * N;

        double sum = 0.0;
        if (kinds[gb] <= kMaxKinds) {
            int hist[kMaxKinds];
            for (int v = 0; v < kinds[gb]; ++v) hist[v] = 0;

            int start = 0;
            while (start < N) {
                // individuals start .. end-1 have the same value in a,
                // count their values in b
                int end = start;
                while (end < N && a[oa[end]] == a[oa[start]]) {
                    ++hist[b[oa[end]]];
                    ++end;
                }
                for (int j = start; j < end; ++j) {
                    int v = b[oa[j]];
                    if (hist[v] > 0) {
                        sum += hist[v] * log2((double)hist[v]);
                        hist[v] = 0;
                    }
                }
                start = end;
            }
        } else {
            // both groups have more than kMaxKinds values, so the runs of a
            // are short: count each value of b in its run directly
            int start = 0;
            while (start < N) {
                int end = start;
                while (end < N && a[oa[end]] == a[oa[start]]) ++end;
                for (int j = start; j < end; ++j) {
                    int v = b[oa[j]];
                    bool seen = false;
                    for (int q = start; q < j && !seen; ++q) seen = b[oa[q]] == v;
                    if (seen) continue;
                    int c = 1;
                    for (int q = j + 1; q < end; ++q) c += b[oa[q]] == v;
                    if (c > 1) sum += c * log2((double)c);
                }
                start = end;
            }
        }
        return sum;
    }
};

// gpu memory is kept between calls, allocating it every generation is slow
struct Buffers {
    thrust::device_vector<int> codes, order, kinds, a, b;
    thrust::device_vector<double> out;
};

// order the individuals of one group by code and renumber the codes 0, 1, 2, ...
// returns how many different values the group has
static int sortGroup(const int* c, int* o, int* d, int N, std::vector<int>& pos)
{
    int lo = c[0], hi = c[0];
    for (int i = 1; i < N; ++i) {
        lo = std::min(lo, c[i]);
        hi = std::max(hi, c[i]);
    }

    if (lo >= 0 && hi < 8 * N) {
        // counting sort, the codes are small numbers
        pos.assign(hi + 2, 0);
        for (int i = 0; i < N; ++i) ++pos[c[i] + 1];
        for (int v = 0; v <= hi; ++v) pos[v + 1] += pos[v];
        for (int i = 0; i < N; ++i) o[pos[c[i]]++] = i;
    } else {
        for (int i = 0; i < N; ++i) o[i] = i;
        std::sort(o, o + N, [c](int x, int y) { return c[x] < c[y]; });
    }

    int id = 0;
    for (int i = 0; i < N; ++i) {
        if (i > 0 && c[o[i]] != c[o[i - 1]]) ++id;
        d[o[i]] = id;
    }
    return id + 1;
}

// stops the program when there is no gpu, checked once
static void needGpu()
{
    static const bool ok = [] {
        int n = 0;
        return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
    }();
    if (!ok) {
        std::fprintf(stderr, "no gpu found\n");
        std::exit(1);
    }
}

void gpuPairCount(const std::vector<int>& codes, int N, bool fresh,
                  const std::vector<int>& pa, const std::vector<int>& pb,
                  std::vector<double>& out)
{
    needGpu();

    try {
        const int G = static_cast<int>(codes.size() / N);
        static std::vector<int> dense, order, kinds;
        static Buffers* buf = new Buffers;   // never freed, the driver is gone at exit
        static int ready = 0;                // groups that are already on the gpu
        if (fresh) ready = 0;

        dense.resize(codes.size());
        order.resize(codes.size());
        kinds.resize(G);

        // only the groups added since the last call
        #pragma omp parallel
        {
            std::vector<int> pos;
            #pragma omp for
            for (int g = ready; g < G; ++g) {
                kinds[g] = sortGroup(&codes[(std::size_t)g * N], &order[(std::size_t)g * N],
                                     &dense[(std::size_t)g * N], N, pos);
            }
        }

        const std::size_t from = (std::size_t)ready * N;
        if (ready == 0) {
            // merged groups are added later, at most as many as there are now
            buf->codes.reserve(2 * codes.size());
            buf->order.reserve(2 * codes.size());
            buf->kinds.reserve(2 * G);
        }
        buf->codes.resize(codes.size());
        buf->order.resize(codes.size());
        buf->kinds.resize(G);
        thrust::copy(dense.begin() + from, dense.end(), buf->codes.begin() + from);
        thrust::copy(order.begin() + from, order.end(), buf->order.begin() + from);
        thrust::copy(kinds.begin() + ready, kinds.end(), buf->kinds.begin() + ready);
        ready = G;

        buf->a.assign(pa.begin(), pa.end());
        buf->b.assign(pb.begin(), pb.end());
        buf->out.resize(pa.size());

        thrust::transform(buf->a.begin(), buf->a.end(), buf->b.begin(), buf->out.begin(),
                          PairCount(thrust::raw_pointer_cast(buf->codes.data()),
                                    thrust::raw_pointer_cast(buf->order.data()),
                                    thrust::raw_pointer_cast(buf->kinds.data()), N));

        out.resize(pa.size());
        thrust::copy(buf->out.begin(), buf->out.end(), out.begin());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gpu error (%s)\n", e.what());
        std::exit(1);
    }
}
