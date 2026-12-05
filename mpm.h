#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "codetable.h"
#include "point.h"

class Group {
public:
    std::uint64_t num_counts;
    std::vector<std::size_t> indices{};
    double mdl;      // model complexity + population complexity

    Group();
    std::size_t size() const noexcept;
    Group merge(const Group&) const;
};

// points[subproblem][individual]
double groupMDL(const Group&, const std::vector<std::vector<Point>>& points);

std::vector<Group> buildMPM(
    const std::vector<std::vector<Point>>& points,
    const std::vector<CodeTable>&);
