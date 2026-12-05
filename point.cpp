#include <utility>

#include "point.h"

Point::Point():code(-1){}

Point::Point(std::vector<double>&& comp):code(-1), components(std::move(comp)) {}
