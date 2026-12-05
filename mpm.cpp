#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <queue>
#include <unordered_map>
#include <utility>

#include "mpm.h"
#include "parameter.h"

#ifdef USE_GPU
#include "gpu_mpm.h"
#endif

using namespace std;

Group::Group() : num_counts{1}, mdl{-1} {}
size_t Group::size() const noexcept { return indices.size(); }

Group Group::merge(const Group& other) const {
    Group merged;
    merged.indices.reserve(size() + other.size());
    std::merge(indices.begin(), indices.end(),
               other.indices.begin(), other.indices.end(),
               std::back_inserter(merged.indices));

    std::uint64_t a = num_counts, b = other.num_counts;
    merged.num_counts = (b != 0 && a > UINT64_MAX / b)
                      ? UINT64_MAX
                      : a * b;
    return merged;
}

// most slots the counting table of one thread may use (4 MB of int)
static const std::size_t kMaxSlots = std::size_t(1) << 20;

double groupMDL(const Group& group,
                const std::vector<std::vector<Point>>& points)
{
    const size_t N = static_cast<size_t>(Parameter::pop_size);
    const size_t D = group.size();
    const auto& idx = group.indices;

    // id[i] : which combination of codes individual i has, 0, 1, 2, ...
    // in the order they first appear. the codes are combined one subproblem
    // at a time, so two different combinations never get the same id
    std::vector<std::uint32_t> id(N, 0);
    std::size_t kinds = 1;

    // slot[id * C + code] : new id of (id, code), -1 when not seen yet.
    // a table is much faster than a hash map; it is kept for the next call,
    // so only the slots that were used are set back to -1
    thread_local std::vector<int> slot;
    thread_local std::vector<std::size_t> used;
    std::unordered_map<std::uint64_t, std::uint32_t> ids;   // when the table would be too big

    for (size_t k = 0; k < D; ++k) {
        const auto& col = points[idx[k]];
        int maxCode = 0;
        for (size_t i = 0; i < N; ++i) maxCode = std::max(maxCode, col[i].code);
        const std::size_t C = static_cast<std::size_t>(maxCode) + 1;

        if (kinds * C <= kMaxSlots) {
            if (slot.size() < kinds * C) slot.resize(kinds * C, -1);
            used.clear();
            for (size_t i = 0; i < N; ++i) {
                const std::size_t key = id[i] * C + static_cast<std::size_t>(col[i].code);
                if (slot[key] < 0) {
                    slot[key] = static_cast<int>(used.size());
                    used.push_back(key);
                }
                id[i] = static_cast<std::uint32_t>(slot[key]);
            }
            for (std::size_t key : used) slot[key] = -1;
            kinds = used.size();
        } else {
            ids.clear();
            ids.reserve(N);
            for (size_t i = 0; i < N; ++i) {
                const std::uint64_t key = (std::uint64_t(id[i]) << 32)
                                        | static_cast<std::uint32_t>(col[i].code);
                id[i] = ids.emplace(key, static_cast<std::uint32_t>(ids.size())).first->second;
            }
            kinds = ids.size();
        }
    }

    std::vector<std::size_t> count(kinds, 0);
    for (size_t i = 0; i < N; ++i) ++count[id[i]];

    double sum = 0.0;
    for (std::size_t cnt : count) {
        double p = double(cnt) / N;
        sum -= p * std::log2(p);
    }
    double populationComplexity = sum * N;
    double modelComplexity = std::log2(N + 1.0) * (group.num_counts - 1);
    return modelComplexity + populationComplexity;
}

struct MergeCand {
    size_t i, j;
    double gain;
    double mdl;   // mdl of the merged group
};
struct Cmp {
    bool operator()(MergeCand const& a, MergeCand const& b) const {
        return a.gain < b.gain;  // max-heap
    }
};

std::vector<Group> buildMPM(
    const std::vector<std::vector<Point>>& points,
    const std::vector<CodeTable>& codeTables)
{
    const size_t D = codeTables.size();

    std::vector<Group> groups;
    groups.reserve(D);
    for (size_t i = 0; i < D; ++i) {
        Group g;
        g.indices.push_back(i);
        g.num_counts = codeTables[i].Table.size();
        g.mdl = groupMDL(g, points);
        groups.push_back(std::move(g));
    }

    size_t G = groups.size();
    std::vector<bool> alive(G, true);

#ifdef USE_GPU
    // codes[g * N + i] : value of individual i in group g
    const size_t N = static_cast<size_t>(Parameter::pop_size);
    std::vector<int> codes(G * N);
    for (size_t g = 0; g < G; ++g) {
        for (size_t i = 0; i < N; ++i) {
            codes[g * N + i] = points[g][i].code;
        }
    }
    bool gpuFresh = true;   // the gpu has not seen these codes yet
#endif

    std::priority_queue<MergeCand, std::vector<MergeCand>, Cmp> heap;

    // push every pair (pa[p], pb[p]) that is better merged
    auto addCandidates = [&](const std::vector<int>& pa, const std::vector<int>& pb) {
        std::vector<double> sumLog;
#ifdef USE_GPU
        // every pair is scored on the gpu
        if (!pa.empty()) {
            gpuPairCount(codes, static_cast<int>(N), gpuFresh, pa, pb, sumLog);
            gpuFresh = false;
        }
#endif
        // mdl of every merged pair, in parallel with openmp when there are 16 or more
        const int P = static_cast<int>(pa.size());
        std::vector<double> mdl(pa.size());
        #pragma omp parallel for schedule(dynamic, 8) if(P >= 16)
        for (int p = 0; p < P; ++p) {
            Group tmp = groups[pa[p]].merge(groups[pb[p]]);
            if (sumLog.empty()) {
                mdl[p] = groupMDL(tmp, points);
            } else {
                // sumLog comes from the gpu
                const double n = static_cast<double>(Parameter::pop_size);
                mdl[p] = std::log2(n + 1.0) * (tmp.num_counts - 1)
                       + n * std::log2(n) - sumLog[p];
            }
        }

        for (size_t p = 0; p < pa.size(); ++p) {
            const size_t a = pa[p], b = pb[p];
            double gain = (groups[a].mdl + groups[b].mdl) - mdl[p];
            if (gain > 0.0) {
                heap.push({a, b, gain, mdl[p]});
            }
        }
    };

    std::vector<int> pa, pb;
    for (size_t i = 0; i < G; ++i) {
        for (size_t j = i + 1; j < G; ++j) {
            pa.push_back(static_cast<int>(i));
            pb.push_back(static_cast<int>(j));
        }
    }
    addCandidates(pa, pb);

    while (!heap.empty()) {
        auto top = heap.top(); heap.pop();
        if (!alive[top.i] || !alive[top.j]) continue;

        Group newG = groups[top.i].merge(groups[top.j]);
        newG.mdl = top.mdl;

        size_t newIdx = groups.size();
        groups.push_back(std::move(newG));
        alive.push_back(true);
        alive[top.i] = alive[top.j] = false;

#ifdef USE_GPU
        // codes of the new group : one id for every different (i, j) value
        std::unordered_map<long long, int> ids;
        codes.resize((newIdx + 1) * N);
        for (size_t i = 0; i < N; ++i) {
            long long key = (static_cast<long long>(codes[top.i * N + i]) << 32)
                          | codes[top.j * N + i];
            auto it = ids.find(key);
            if (it == ids.end()) {
                it = ids.emplace(key, static_cast<int>(ids.size())).first;
            }
            codes[newIdx * N + i] = it->second;
        }
#endif

        pa.clear();
        pb.clear();
        for (size_t k = 0; k < newIdx; ++k) {
            if (!alive[k]) continue;
            pa.push_back(static_cast<int>(k));
            pb.push_back(static_cast<int>(newIdx));
        }
        addCandidates(pa, pb);
    }

    std::vector<Group> result;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (alive[i]) {
            result.push_back(std::move(groups[i]));
        }
    }
    return result;
}
