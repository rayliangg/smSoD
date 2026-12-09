#pragma once

#include <cstddef>
#include <vector>

#include "bound.h"
#include "codetable.h"
#include "point.h"
#include "random.hpp"

class Region {
public:
    std::vector<Point*> points;
    std::size_t dimensions;
    std::vector<Bound> bounds;
    
    static std::size_t maxPoints;

    Region(std::size_t dims);

    void insertPoints(std::vector<Point>& newPoints);
    void split(CodeTable& CT, RandomGenerator& rng);
    Point getRandomPoint(RandomGenerator& rng) const;
    Point findBestSplitPoint(RandomGenerator& rng) const;
};