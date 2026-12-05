#include <algorithm>
#include <cstdint>
#include <stack>
#include <unordered_map>
#include <utility>

#include "parameter.h"
#include "region.h"

// 128-bit mask kept in two 64-bit integers
struct MaskType {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    void set(std::size_t d, bool v) {
        if (d < 64) lo |= static_cast<std::uint64_t>(v) << d;
        else        hi |= static_cast<std::uint64_t>(v) << (d - 64);
    }
    bool get(std::size_t d) const {
        return d < 64 ? (lo >> d) & 1 : (hi >> (d - 64)) & 1;
    }
    bool operator==(const MaskType& o) const { return lo == o.lo && hi == o.hi; }
};

// Custom hash for 128-bit mask: xor upper and lower 64 bits
struct MaskHash {
    std::size_t operator()(const MaskType& m) const noexcept {
        return static_cast<std::size_t>(m.lo ^ m.hi);
    }
};

// which side of the split point p is on, one bit per dimension
static MaskType maskOf(const Point& p, const Point& split) {
    MaskType mask;
    for (std::size_t d = 0; d < split.components.size(); ++d) {
        mask.set(d, p.components[d] > split.components[d]);
    }
    return mask;
}

// up to this many dimensions, findBestSplitPoint counts in an array
// (2^kMaxArrayDims slots, kept between calls) instead of a hash map
static const std::size_t kMaxArrayDims = 16;

std::size_t Region::maxPoints = 0;

Region::Region(std::size_t dims)
    : dimensions(dims), bounds(dims)
{}

void Region::insertPoints(std::vector<Point>& newPoints) {
    points.reserve(static_cast<std::size_t>(Parameter::pop_size));
    for (auto& p : newPoints) {
        points.push_back(&p);
    }
}

void Region::split(CodeTable& CT, RandomGenerator& rng) {
    int code = 0;   // next code of this subproblem
    std::stack<Region> stk;
    stk.push(*this);

    while (!stk.empty()) {
        Region curr = std::move(stk.top());
        stk.pop();

        // 1. Choose split point
        Point bestPt = (curr.points.size() <= static_cast<std::size_t>(Parameter::tour_size))
            ? curr.getRandomPoint(rng)
            : curr.findBestSplitPoint(rng);

        std::unordered_map<MaskType, std::vector<Point*>, MaskHash> buckets;
        buckets.reserve(curr.points.size());

        // 2. Assign points to buckets by side mask (one bit per dimension)
        for (Point* p : curr.points) {
            buckets[maskOf(*p, bestPt)].push_back(p);
        }

        // 3. Create children or finalize
        for (auto& kv : buckets) {
            MaskType mask = kv.first;
            auto& pts = kv.second;

            Region child(curr.dimensions);
            for (std::size_t d = 0; d < curr.dimensions; ++d) {
                bool bit = mask.get(d);
                if (bit) {
                    child.bounds[d].lower = bestPt.components[d];
                    child.bounds[d].upper = curr.bounds[d].upper;
                } else {
                    child.bounds[d].lower = curr.bounds[d].lower;
                    child.bounds[d].upper = bestPt.components[d];
                }
            }
            child.points = std::move(pts);

            bool canSplit = child.points.size() >= maxPoints
                          && std::all_of(child.bounds.begin(), child.bounds.end(),
                                         [](Bound const& b){ return (b.upper - b.lower) >= Parameter::min_bound; });

            if (canSplit) {
                stk.push(std::move(child));
            } else {
                for (auto* p : child.points) {
                    p->code = code;
                }
                CT.add(std::move(child.bounds));
                ++code;
            }
        }
    }
}

Point Region::findBestSplitPoint(RandomGenerator& rng) const {
    Point bestPt;
    int bestMax = -1;

    for (int t = 0; t < 5; ++t) {
        Point trial = getRandomPoint(rng);

        int curMax = 0;
        if (dimensions <= kMaxArrayDims) {
            // few dimensions: the mask is a small number, so count in an array.
            // the array is kept for the next call, only the used counts are set back to 0
            thread_local std::vector<int> counts;
            thread_local std::vector<std::uint32_t> masks;
            counts.resize(std::size_t(1) << kMaxArrayDims, 0);
            masks.clear();
            for (Point* p : points) {
                const auto m = static_cast<std::uint32_t>(maskOf(*p, trial).lo);
                masks.push_back(m);
                int c = ++counts[m];
                if (c > curMax) curMax = c;
            }
            for (std::uint32_t m : masks) counts[m] = 0;
        } else {
            std::unordered_map<MaskType, int, MaskHash> counts;
            counts.reserve(points.size());
            for (Point* p : points) {
                int c = ++counts[maskOf(*p, trial)];
                if (c > curMax) curMax = c;
            }
        }
        if (curMax > bestMax) {
            bestMax = curMax;
            bestPt = std::move(trial);
        }
    }
    return bestPt;
}

Point Region::getRandomPoint(RandomGenerator& rng) const {
    std::vector<double> comps(dimensions);
    for (std::size_t d = 0; d < dimensions; ++d) {
        comps[d] = rng.uniform(bounds[d].lower, bounds[d].upper);
    }
    return Point(std::move(comps));
}
