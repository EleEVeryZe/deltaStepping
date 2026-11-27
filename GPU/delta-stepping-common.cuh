#ifndef DELTA_STEPPING_COMMON_CUH
#define DELTA_STEPPING_COMMON_CUH

#include <cuda_runtime.h>

#include "../common/weighted_csr.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace delta_stepping {

using Distance = double;
using Bucket = unsigned long long;
using graph_io::CSRGraph;
constexpr Distance INF = std::numeric_limits<Distance>::infinity();
constexpr Bucket NO_BUCKET = ULLONG_MAX;
// The largest double below 2^64 is smaller than the reserved NO_BUCKET ID.
constexpr double BUCKET_LIMIT = 18446744073709551616.0;

inline void checkCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

#define CUDA_CHECK(call) ::delta_stepping::checkCuda((call), #call)

template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;
    explicit DeviceArray(size_t count) { allocate(count); }
    ~DeviceArray() { if (data_) cudaFree(data_); }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    void allocate(size_t count) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_),
                              std::max(count, size_t{1}) * sizeof(T)));
    }

    T* get() const { return data_; }

private:
    T* data_ = nullptr;
};

struct Edge {
    int source;
    int destination;
    Distance weight;
};

// Read an edge list and construct the CSR arrays without sorting the edges.
// The header's edge count describes input lines, not the number of CSR arcs.
inline CSRGraph readTextGraph(std::istream& input, bool directed) {
    long long nodeCount = 0;
    long long edgeCount = 0;
    if (!(input >> nodeCount >> edgeCount) || nodeCount <= 0 || edgeCount < 0 ||
        nodeCount >= INT_MAX || edgeCount > INT_MAX) {
        throw std::runtime_error("Invalid graph header or graph too large for 32-bit CSR indices");
    }

    CSRGraph graph;
    graph.numNodes = static_cast<int>(nodeCount);
    graph.directed = directed;
    graph.rowOffsets.assign(static_cast<size_t>(graph.numNodes) + 1, 0);

    std::vector<Edge> edges;
    edges.reserve(static_cast<size_t>(edgeCount));

    for (long long i = 0; i < edgeCount; ++i) {
        long long source = 0;
        long long destination = 0;
        Distance weight = 0.0;
        if (!(input >> source >> destination >> weight)) {
            throw std::runtime_error("Invalid edge at line " + std::to_string(i + 2));
        }
        if (source < 0 || source >= graph.numNodes ||
            destination < 0 || destination >= graph.numNodes ||
            !std::isfinite(weight) || weight < 0.0) {
            throw std::runtime_error("Out-of-range vertex or invalid weight at line " +
                                     std::to_string(i + 2));
        }

        // CSR indices use int, so even expanded undirected graphs must fit.
        const int arcsToInsert = (!directed && source != destination) ? 2 : 1;
        if (edges.size() > static_cast<size_t>(INT_MAX - arcsToInsert)) {
            throw std::runtime_error("Too many CSR arcs for 32-bit indices");
        }

        edges.push_back({static_cast<int>(source), static_cast<int>(destination), weight});
        ++graph.rowOffsets[static_cast<size_t>(source) + 1];

        if (!directed && source != destination) {
            edges.push_back({static_cast<int>(destination), static_cast<int>(source), weight});
            ++graph.rowOffsets[static_cast<size_t>(destination) + 1];
        }
    }
    graph.numEdges = static_cast<int>(edges.size());

    std::string extra;
    if (input >> extra) {
        throw std::runtime_error("Unexpected content after the declared edges");
    }

    for (int v = 0; v < graph.numNodes; ++v) {
        graph.rowOffsets[v + 1] += graph.rowOffsets[v];
    }

    graph.columnIndices.resize(static_cast<size_t>(graph.numEdges));
    graph.weights.resize(static_cast<size_t>(graph.numEdges));
    std::vector<int> cursor = graph.rowOffsets;

    for (const Edge& edge : edges) {
        const int position = cursor[edge.source]++;
        graph.columnIndices[position] = edge.destination;
        graph.weights[position] = edge.weight;
    }

    return graph;
}

// All fields are scalars. The queue fields are unused by the implicit baseline.
struct Control {
    Bucket nextBucket;
    unsigned long long end;
    unsigned int expanded;
    unsigned int repeatHeavy;
    unsigned int outOfRange;
    unsigned int failure;
    unsigned int rCount;
    unsigned int bucketCount;
    unsigned int entryCount;
    unsigned int currentSlot;
};

enum BucketFailure : unsigned int {
    DIRECTORY_FULL = 1,
    ARENA_FULL,
    ORDINAL_OVERFLOW,
    MISSING_BUCKET_ENTRY
};

struct DeviceGraph {
    int numNodes;
    const int* rowOffsets;
    const int* columnIndices;
    const Distance* weights;
};

struct DeviceState {
    Distance* distances;
    Distance* processedDistance;
    unsigned int* inR;
    Control* control;
    Distance delta;
    Bucket bucket;
};

__device__ __forceinline__ size_t threadIndex() {
    return size_t{blockIdx.x} * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ size_t gridStride() {
    return size_t{blockDim.x} * gridDim.x;
}

__device__ __forceinline__ Distance atomicRead(Distance* address) {
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    return __longlong_as_double(static_cast<long long>(atomicCAS(bits, 0ULL, 0ULL)));
}

// The optional previous value is the value replaced by the successful CAS.
__device__ __forceinline__ bool atomicMinDouble(Distance* address, Distance candidate,
                                                Distance* previous = nullptr) {
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    const auto replacement = static_cast<unsigned long long>(__double_as_longlong(candidate));
    unsigned long long old = atomicCAS(bits, 0ULL, 0ULL);
    while (candidate < __longlong_as_double(static_cast<long long>(old))) {
        const unsigned long long expected = old;
        old = atomicCAS(bits, expected, replacement);
        if (old == expected) {
            if (previous) {
                *previous = __longlong_as_double(static_cast<long long>(expected));
            }
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ Bucket getBucket(Distance distance, Distance delta) {
    const double quotient = floor(distance / delta);
    return quotient < BUCKET_LIMIT ? static_cast<Bucket>(quotient) : NO_BUCKET;
}

// An out-of-range provisional distance can still be replaced by a valid
// one. Test the unsigned total only after all relaxations have finished.
__device__ __forceinline__ Bucket relaxDistance(Distance* distance, Distance candidate,
                                                Distance delta, unsigned int* outOfRange) {
    Distance previous;
    if (!isfinite(candidate) || !atomicMinDouble(distance, candidate, &previous)) {
        return NO_BUCKET;
    }

    const Bucket bucket = getBucket(candidate, delta);
    if (bucket == NO_BUCKET) {
        if (previous == INF) {
            atomicAdd(outOfRange, 1U);
        }
    } else if (previous != INF && getBucket(previous, delta) == NO_BUCKET) {
        atomicSub(outOfRange, 1U);
    }
    return bucket;
}

// Claim a strict improvement over the last expanded distance. In an explicit
// round, several records can address the same vertex concurrently.
__device__ __forceinline__ bool claimExpansion(DeviceState state, int u, Distance& du) {
    du = atomicRead(&state.distances[u]);
    return du != INF && du < atomicRead(&state.processedDistance[u]) &&
           getBucket(du, state.delta) == state.bucket &&
           atomicMinDouble(&state.processedDistance[u], du);
}

template <bool Light, typename Insert>
__device__ __forceinline__ void relaxEdges(DeviceGraph graph, DeviceState state, int u,
                                           Distance du, Insert insert) {
    for (int e = graph.rowOffsets[u]; e < graph.rowOffsets[u + 1]; ++e) {
        const Distance weight = graph.weights[e];
        if ((weight <= state.delta) != Light) {
            continue;
        }

        const Distance candidate = du + weight;
        const int v = graph.columnIndices[e];
        const Bucket bucket = relaxDistance(&state.distances[v], candidate, state.delta,
                                             &state.control->outOfRange);
        if (bucket == NO_BUCKET) {
            continue;
        }

        if constexpr (!Light) {
            // Rounding can leave the result of a heavy edge in this bucket.
            if (bucket == state.bucket) {
                atomicExch(&state.control->repeatHeavy, 1U);
            }
        }
        insert(bucket, v);
    }
}

struct Metrics {
    unsigned long long completedIntervals = 0;
    unsigned long long expansionRounds = 0;
};

inline void writeAdditionalMetrics(const Metrics&) {}

inline void checkBucketRange(unsigned int outOfRange) {
    if (outOfRange != 0) {
        throw std::runtime_error("Distance/delta exceeds the 64-bit bucket index range");
    }
}

inline Control readControl(DeviceState state) {
    Control status{};
    CUDA_CHECK(cudaMemcpy(&status, state.control, sizeof(status), cudaMemcpyDeviceToHost));
    switch (status.failure) {
    case DIRECTORY_FULL:
        throw std::runtime_error("Explicit bucket directory capacity exceeded");
    case ARENA_FULL:
        throw std::runtime_error("Explicit bucket entry arena capacity exceeded");
    case ORDINAL_OVERFLOW:
        throw std::runtime_error("Explicit bucket entry index exceeds 32 bits");
    case MISSING_BUCKET_ENTRY:
        throw std::runtime_error("Explicit bucket entry is missing");
    }
    return status;
}

// The frontier bounds and the kernel launches are the only bucket-specific
// parts of the host loop. Each readControl orders subsequent phases.
template <typename Buckets>
Metrics runDeltaStepping(DeviceGraph graph, DeviceState state, Buckets& buckets,
                         Control status, int numBlocks, int numThreads) {
    Metrics metrics;
    do {
        bool expandedBucket = false;
        bool repeat;
        do {
            bool expandedClosure = false;
            while (buckets.hasLightWork(status)) {
                CUDA_CHECK(cudaMemsetAsync(&state.control->expanded, 0, sizeof(unsigned int)));
                buckets.launchLight(graph, state, status, numBlocks, numThreads);
                status = readControl(state);
                if (status.expanded == 0) {
                    break;
                }
                ++metrics.expansionRounds;
                expandedClosure = true;
            }

            repeat = false;
            if (expandedClosure) {
                expandedBucket = true;
                CUDA_CHECK(cudaMemsetAsync(&state.control->repeatHeavy, 0, sizeof(unsigned int)));
                buckets.launchHeavy(graph, state, status, numBlocks, numThreads);
                status = readControl(state);
                repeat = status.repeatHeavy != 0;
            }
        } while (repeat);

        if (expandedBucket) {
            ++metrics.completedIntervals;
        }

        CUDA_CHECK(cudaMemsetAsync(&state.control->nextBucket, 0xFF, sizeof(Bucket)));
        buckets.launchFindNext(graph, state, status, numBlocks, numThreads);
        status = readControl(state);
        state.bucket = status.nextBucket;
    } while (state.bucket != NO_BUCKET);

    checkBucketRange(status.outOfRange);
    return metrics;
}

inline unsigned long long parseUnsigned(const char* value, const char* argumentName) {
    const std::string text(value);
    if (text.empty() || text[0] == '-') {
        throw std::runtime_error(std::string("Invalid ") + argumentName + ": " + text);
    }

    size_t consumed = 0;
    unsigned long long result = 0;
    try {
        result = std::stoull(text, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid ") + argumentName + ": " + text);
    }
    if (consumed != text.size()) {
        throw std::runtime_error(std::string("Invalid ") + argumentName + ": " + text);
    }
    return result;
}

inline Distance parsePositiveDouble(const char* value, const char* argumentName) {
    const std::string input(value);
    size_t consumed = 0;
    Distance parsed = 0.0;
    try {
        parsed = std::stod(input, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("Invalid ") + argumentName + ": " + input);
    }
    if (consumed != input.size() || !std::isfinite(parsed) || parsed <= 0.0) {
        throw std::runtime_error(std::string("Invalid ") + argumentName + ": " + input);
    }
    return parsed;
}

template <typename Buckets>
class DeltaSteppingSolver {
public:
    static constexpr const char* intervalMetric = "Completed buckets";
    static constexpr const char* roundMetric = "Light relaxation rounds";

    DeltaSteppingSolver(const CSRGraph& graph, int source)
        : inR_(graph.numNodes), control_(1), buckets_(graph, source, status_) {
        CUDA_CHECK(cudaMemsetAsync(inR_.get(), 0, size_t(graph.numNodes) * sizeof(unsigned int)));
        CUDA_CHECK(cudaMemcpy(control_.get(), &status_, sizeof(status_), cudaMemcpyHostToDevice));
    }

    Metrics run(DeviceGraph graph, Distance* distances, Distance* processedDistance,
                Distance delta, int numBlocks, int numThreads) {
        const DeviceState state{distances, processedDistance, inR_.get(), control_.get(), delta, 0};
        return runDeltaStepping(graph, state, buckets_, status_, numBlocks, numThreads);
    }

private:
    DeviceArray<unsigned int> inR_;
    DeviceArray<Control> control_;
    Control status_{};
    Buckets buckets_;
};

template <typename Solver, typename... SolverArgs>
int ssspMain(int argc, char** argv, SolverArgs&&... solverArgs) {
    if (argc < 6 || argc > 8) {
        std::cerr << "Usage: " << argv[0]
                  << " graph source delta numBlocks numThreads"
                  << " [--directed|--undirected] [output.txt]\n";
        return EXIT_FAILURE;
    }

    try {
        const std::string filename = argv[1];
        const unsigned long long sourceArgument = parseUnsigned(argv[2], "source");
        const Distance delta = parsePositiveDouble(argv[3], "delta");
        const unsigned long long blocksArgument = parseUnsigned(argv[4], "numBlocks");
        const unsigned long long threadsArgument = parseUnsigned(argv[5], "numThreads");

        bool directed = false; // Default: undirected graph.
        bool hasGraphFlag = false;
        std::string outputFilename;
        for (int i = 6; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--directed" || argument == "--undirected") {
                if (hasGraphFlag) {
                    throw std::runtime_error("Specify only one graph direction flag");
                }
                directed = (argument == "--directed");
                hasGraphFlag = true;
            } else if (!argument.empty() && argument[0] == '-') {
                throw std::runtime_error("Unknown option: " + argument);
            } else if (outputFilename.empty()) {
                outputFilename = argument;
            } else {
                throw std::runtime_error("Multiple output filenames provided");
            }
        }

        if (blocksArgument == 0 || threadsArgument == 0 ||
            blocksArgument > INT_MAX || threadsArgument > INT_MAX) {
            throw std::runtime_error("numBlocks and numThreads must be positive");
        }

        const int numBlocks = static_cast<int>(blocksArgument);
        const int numThreads = static_cast<int>(threadsArgument);
        std::ifstream graphInput(filename, std::ios::binary);
        if (!graphInput) {
            throw std::runtime_error("Cannot open graph file: " + filename);
        }
        const bool prepared = graph_io::isWeightedCsr(graphInput);
        const CSRGraph graph = prepared ? graph_io::readWeightedCsr(graphInput)
                                        : readTextGraph(graphInput, directed);
        if (prepared && hasGraphFlag && directed != graph.directed) {
            throw std::runtime_error("Direction flag conflicts with the prepared CSR");
        }

        if (sourceArgument >= static_cast<unsigned long long>(graph.numNodes)) {
            throw std::runtime_error("Source vertex is outside the graph");
        }
        const int source = static_cast<int>(sourceArgument);

        cudaDeviceProp deviceProperties{};
        CUDA_CHECK(cudaGetDeviceProperties(&deviceProperties, 0));
        if (numThreads > deviceProperties.maxThreadsPerBlock ||
            numBlocks > deviceProperties.maxGridSize[0]) {
            throw std::runtime_error("The requested CUDA launch configuration is not supported");
        }

        const size_t vertexBytes = static_cast<size_t>(graph.numNodes) * sizeof(Distance);
        const size_t rowBytes = (static_cast<size_t>(graph.numNodes) + 1) * sizeof(int);
        const size_t columnBytes = static_cast<size_t>(graph.numEdges) * sizeof(int);
        const size_t weightBytes = static_cast<size_t>(graph.numEdges) * sizeof(Distance);

        DeviceArray<int> dRowOffsets(static_cast<size_t>(graph.numNodes) + 1);
        DeviceArray<int> dColumnIndices(graph.numEdges);
        DeviceArray<Distance> dWeights(graph.numEdges);
        DeviceArray<Distance> dDistances(graph.numNodes);
        DeviceArray<Distance> dProcessedDistance(graph.numNodes);
        std::vector<Distance> distances(static_cast<size_t>(graph.numNodes), INF);
        CUDA_CHECK(cudaMemcpy(dRowOffsets.get(), graph.rowOffsets.data(), rowBytes,
                              cudaMemcpyHostToDevice));
        if (graph.numEdges > 0) {
            CUDA_CHECK(cudaMemcpy(dColumnIndices.get(), graph.columnIndices.data(), columnBytes,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dWeights.get(), graph.weights.data(), weightBytes,
                                  cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaMemcpy(dProcessedDistance.get(), distances.data(), vertexBytes,
                              cudaMemcpyHostToDevice));
        distances[source] = 0.0;
        CUDA_CHECK(cudaMemcpy(dDistances.get(), distances.data(), vertexBytes,
                              cudaMemcpyHostToDevice));
        Solver solver(graph, source, std::forward<SolverArgs>(solverArgs)...);
        const DeviceGraph deviceGraph{graph.numNodes, dRowOffsets.get(), dColumnIndices.get(),
                                      dWeights.get()};

        CUDA_CHECK(cudaDeviceSynchronize());
        const auto startTime = std::chrono::steady_clock::now();
        const auto metrics = solver.run(deviceGraph, dDistances.get(), dProcessedDistance.get(),
                                        delta, numBlocks, numThreads);
        CUDA_CHECK(cudaDeviceSynchronize());
        const auto endTime = std::chrono::steady_clock::now();

        CUDA_CHECK(cudaMemcpy(distances.data(), dDistances.get(), vertexBytes,
                              cudaMemcpyDeviceToHost));

        std::ofstream outputFile;
        std::ostream* output = &std::cout;
        if (!outputFilename.empty()) {
            outputFile.open(outputFilename);
            if (!outputFile) {
                throw std::runtime_error("Cannot open output file: " + outputFilename);
            }
            output = &outputFile;
        }

        *output << std::setprecision(std::numeric_limits<Distance>::max_digits10);
        *output << "node distance\n";
        for (int node = 0; node < graph.numNodes; ++node) {
            *output << node << ' ';
            if (distances[node] == INF) {
                *output << "INF";
            } else {
                *output << distances[node];
            }
            *output << '\n';
        }

        const double elapsedMs =
            std::chrono::duration<double, std::milli>(endTime - startTime).count();
        std::cerr << "Nodes: " << graph.numNodes << ", CSR arcs: " << graph.numEdges << '\n'
                  << "Graph: " << (graph.directed ? "directed" : "undirected") << '\n'
                  << "Source: " << source << ", delta: " << delta << '\n'
                  << "Blocks: " << numBlocks << ", threads per block: " << numThreads << '\n'
                  << Solver::intervalMetric << ": " << metrics.completedIntervals << '\n'
                  << Solver::roundMetric << ": " << metrics.expansionRounds << '\n'
                  << "Processing time (ms): " << elapsedMs << '\n';
        writeAdditionalMetrics(metrics);

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}

template <typename Buckets>
int baselineMain(int argc, char** argv) {
    return ssspMain<DeltaSteppingSolver<Buckets>>(argc, argv);
}

}  // namespace delta_stepping

#endif
