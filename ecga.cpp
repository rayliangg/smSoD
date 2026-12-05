#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/file.h>

#include "ecga.h"
#include "objfun.h"
#include "parameter.h"
#include "random.hpp"
#include "region.h"

using std::size_t;

Ecga::Ecga() noexcept
    : population(Parameter::pop_size),
      mating_pool(Parameter::pop_size)
{
    std::size_t max_block = 0;
    for (const auto& sub : Parameter::dim_subproblems) {
        max_block = std::max(max_block, sub.size());
    }
    decoded_gene_buffer_.reserve(std::max<std::size_t>(1, max_block));

    for (auto& ind : population) {
        ind.random();
    }
}

void Ecga::adjustMinBoundFromTopQuartile() noexcept {
    const size_t popSz = population.size();
    const size_t k     = popSz / 4;
    std::nth_element(population.begin(), population.begin() + k, population.end(), compareChromosome);

    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) sum += population[i].fitness;
    const double mu = sum / k;

    double sq = 0.0;
    for (size_t i = 0; i < k; ++i) {
        const double d = population[i].fitness - mu;
        sq += d * d;
    }
    const double sigma = std::sqrt(sq / k);

    if (sigma < Parameter::min_bound) {
        Parameter::min_bound = std::max(Parameter::min_bound / 1.05, 1e-13);
    }
}

void Ecga::run() noexcept {
    for (int gen = 1; gen < Parameter::max_gen; ++gen) {
        evaluate();
        adjustMinBoundFromTopQuartile();
        tournamentSelection();

        preEncode(points_);

        std::vector<CodeTable> codeTables(Parameter::dim_subproblems.size());
        encode(points_, codeTables);

        auto groups = buildMPM(points_, codeTables);
        generatePopulation(groups, codeTables, points_);
    }
    evaluate();
    const auto it = std::min_element(population.begin(), population.end(), compareChromosome);
    writeCSV(*it);
}

void Ecga::evaluate() noexcept {
    const int N = static_cast<int>(population.size());
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        population[i].evaluate();
    }
}

size_t Ecga::tournamentWinner(const std::vector<size_t>& order,
                              size_t start,
                              size_t tournament_size) const noexcept
{
    size_t winner = order[start];
    const size_t end = std::min(start + tournament_size, order.size());
    for (size_t i = start + 1; i < end; ++i) {
        if (population[order[i]].fitness < population[winner].fitness) {
            winner = order[i];
        }
    }
    return winner;
}

void Ecga::tournamentSelection() noexcept {
    const size_t N = population.size();
    const size_t s = Parameter::tour_size;
    std::vector<size_t> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), randomGenerator.engine());

    size_t pick = 0;
    for (size_t i = 0; i < N; ++i) {
        if (pick + s > N) {
            std::shuffle(order.begin(), order.end(), randomGenerator.engine());
            pick = 0;
        }
        size_t win = tournamentWinner(order, pick, s);
        mating_pool[i] = population[win];
        pick += s;
    }
}

void Ecga::preEncode(std::vector<std::vector<Point>>& points) noexcept {
    const size_t N = population.size();
    const size_t D = Parameter::dim_subproblems.size();
    points.resize(D);
    #pragma omp parallel for
    for (int j = 0; j < static_cast<int>(D); ++j) {
        const auto& sub = Parameter::dim_subproblems[j];
        auto& col = points[j];
        col.resize(N);
        for (size_t i = 0; i < N; ++i) {
            Point& p = col[i];
            p.components.resize(sub.size());
            for (size_t k = 0; k < sub.size(); ++k) {
                p.components[k] = mating_pool[i].genes[sub[k]];
            }
        }
    }
}

void Ecga::encode(std::vector<std::vector<Point>>& points,
                  std::vector<CodeTable>& codeTables) noexcept
{
    Region::maxPoints = static_cast<size_t>(Parameter::pop_size * Parameter::split_rate);
    const size_t D = points.size();

    // one seed per subproblem, so the result is the same with any number of threads
    std::vector<std::uint32_t> seeds(D);
    for (size_t i = 0; i < D; ++i) {
        seeds[i] = static_cast<std::uint32_t>(randomGenerator.engine()());
    }

    // with openmp the subproblems are split in parallel
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < static_cast<int>(D); ++i) {
        RandomGenerator rng;
        rng.seed(static_cast<long>(seeds[i]));
        Region subRegion(points[i].front().components.size());
        subRegion.insertPoints(points[i]);
        subRegion.split(codeTables[i], rng);
    }
    Parameter::split_rate *= Parameter::decrease_rate;
}

void Ecga::generatePopulation(const std::vector<Group>& groups,
                              const std::vector<CodeTable>& codeTables,
                              const std::vector<std::vector<Point>>& points) noexcept
{
    const size_t popSize = population.size();
    const size_t numCross = static_cast<size_t>(popSize * Parameter::cross_prob);
    const size_t remain   = popSize - numCross;

    const auto& dimSub = Parameter::dim_subproblems;
    auto& popData       = population;
    const auto& pool    = mating_pool;

    for (size_t k = 0; k < numCross; ++k) {
        auto& child = popData[k];
        for (const auto& g : groups) {
            // the whole group comes from one parent, so the subproblems
            // the mpm put together keep the combination of codes they had
            const size_t parent = randomGenerator.uniform(0, static_cast<int>(popSize - 1));
            for (auto idx : g.indices) {
                const auto& pt     = points[idx][parent];
                codeTables[idx].sampleInto(static_cast<std::size_t>(pt.code), decoded_gene_buffer_);
                const auto& sub    = dimSub[idx];
                for (size_t t = 0; t < sub.size(); ++t) {
                    child.genes[sub[t]] = decoded_gene_buffer_[t];
                }
            }
        }
    }

    // Select the `remain` best (lowest fitness) from mating pool without copying all chromosomes.
    std::vector<size_t> pool_rank(popSize);
    std::iota(pool_rank.begin(), pool_rank.end(), 0);
    std::nth_element(pool_rank.begin(), pool_rank.begin() + remain, pool_rank.end(),
                     [&](size_t a, size_t b) { return pool[a].fitness < pool[b].fitness; });
    for (size_t i = 0; i < remain; ++i) {
        popData[numCross + i] = pool[pool_rank[i]];
    }
}

void Ecga::writeCSV(const Chromosome& best) const noexcept {
    // one line, written at once so lines of runs that write together do not mix
    std::ostringstream row;
    row << Parameter::m << ','
        << Parameter::k << ','
        << Parameter::len_chromo << ','
        << "smsod" << ','
        << Parameter::nfe.load() << ','
        << Parameter::seed << ','
        << std::scientific << std::setprecision(16)
        << (best.fitness - globalMinimum)
        << '\n';

    std::FILE* f = std::fopen(Parameter::output_file.c_str(), "a");
    if (f == nullptr) {
        // print the result so it is not lost
        std::cerr << "cannot write " << Parameter::output_file << ", result: error = "
                  << std::scientific << std::setprecision(16)
                  << (best.fitness - globalMinimum) << "\n";
        std::exit(1);
    }

    // lock the file, so only one run checks for the header and writes at a time
    flock(fileno(f), LOCK_EX);
    std::fseek(f, 0, SEEK_END);
    std::string text;
    if (std::ftell(f) == 0) {
        text = "m,k,length,mode,eva_fun,seed,error\n";
    }
    text += row.str();
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size()
                 && std::fflush(f) == 0;
    flock(fileno(f), LOCK_UN);
    std::fclose(f);

    if (!ok) {
        std::cerr << "cannot write " << Parameter::output_file << ", result: " << row.str();
        std::exit(1);
    }
}
