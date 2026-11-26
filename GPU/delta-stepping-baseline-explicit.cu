// Host-driven Delta-stepping SSSP with explicit GPU bucket worklists.
// The CLI and graph formats match delta-stepping-baseline.cu.

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>

#include "../common/weighted_csr.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Distance = double;
using Bucket = unsigned long long;
using graph_io::CSRGraph;
constexpr Distance INF = std::numeric_limits<Distance>::infinity();
constexpr Bucket NO_BUCKET = ULLONG_MAX;
// double cannot represent 2^64 - 1 exactly; test against 2^64 instead.
constexpr double BUCKET_LIMIT = 18446744073709551616.0;

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t error = (call);                                           \
        if (error != cudaSuccess) {                                           \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__     \
                      << ": " << cudaGetErrorString(error) << '\n';          \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                     \
    } while (0)

struct Edge {
    int source;
    int destination;
    Distance weight;
};

// Read an edge list and construct the CSR arrays without sorting the edges.
// The header's edge count describes input lines, not the number of CSR arcs.
CSRGraph readTextGraph(std::istream& input, bool directed) {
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

template <typename T>
class DeviceArray {
public:
    DeviceArray() = default;
    explicit DeviceArray(size_t count) { allocate(count); }
    ~DeviceArray() { if (data_) cudaFree(data_); }

    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T* get() const { return data_; }

    // The caller discards the old contents when reserving scratch space.
    void allocate(size_t count) {
        if (data_) {
            CUDA_CHECK(cudaFree(data_));
        }
        const size_t bytes = std::max(count, size_t{1}) * sizeof(T);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), bytes));
    }

private:
    T* data_ = nullptr;
};

struct BucketList {
    int* vertices = nullptr;
    unsigned int size = 0;
    unsigned int capacity = 0;
};

// Pool small lists in slabs so even a bucket with one vertex only needs a
// suballocation. Large lists use the CUDA stream-ordered pool. All accesses
// and releases are ordered on the default stream.
class BucketStorage {
public:
    ~BucketStorage() {
        for (int* slab : slabs_) {
            cudaFree(slab);
        }
    }

    void reserve(BucketList& list, unsigned int needed, unsigned int numNodes) {
        if (needed <= list.capacity) {
            return;
        }
        unsigned int capacity = 1;
        int* vertices = nullptr;
        if (needed <= smallLimit) {
            unsigned int sizeClass = 0;
            while (capacity < needed) {
                capacity *= 2;
                ++sizeClass;
            }
            vertices = allocateSmall(sizeClass, capacity);
        } else {
            capacity = std::max(needed, std::min(numNodes, 2 * list.capacity));
            CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&vertices),
                                       size_t{capacity} * sizeof(int), 0));
        }
        if (list.size != 0) {
            CUDA_CHECK(cudaMemcpyAsync(vertices, list.vertices, size_t{list.size} * sizeof(int),
                                       cudaMemcpyDeviceToDevice));
        }
        release(list);
        list.vertices = vertices;
        list.capacity = capacity;
    }

    void release(const BucketList& list) {
        if (!list.vertices) {
            return;
        }
        if (list.capacity > smallLimit) {
            CUDA_CHECK(cudaFreeAsync(list.vertices, 0));
        } else {
            unsigned int sizeClass = 0;
            for (unsigned int capacity = list.capacity; capacity > 1; capacity /= 2) {
                ++sizeClass;
            }
            classes_[sizeClass].free.push_back(list.vertices);
        }
    }

private:
    static constexpr unsigned int numClasses = 13;
    static constexpr unsigned int smallLimit = 1U << (numClasses - 1);
    static constexpr unsigned int slabEntries = 1U << 16;

    struct SizeClass {
        std::vector<int*> free;
        int* slab = nullptr;
        unsigned int used = slabEntries;
    };

    int* allocateSmall(unsigned int sizeClass, unsigned int capacity) {
        SizeClass& storage = classes_[sizeClass];
        if (!storage.free.empty()) {
            int* result = storage.free.back();
            storage.free.pop_back();
            return result;
        }
        if (storage.used == slabEntries) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&storage.slab),
                                  size_t{slabEntries} * sizeof(int)));
            slabs_.push_back(storage.slab);
            storage.used = 0;
        }
        int* result = storage.slab + storage.used;
        storage.used += capacity;
        return result;
    }

    std::array<SizeClass, numClasses> classes_;
    std::vector<int*> slabs_;
};

struct RoundCounts {
    unsigned int nextCount;
    unsigned int expanded;
};

struct Control {
    RoundCounts round;
    unsigned int rCount;
    unsigned int dirtyCount;
    unsigned int bucketOverflow;
    int runCount;
};

struct DeviceGraph {
    const int* rowOffsets;
    const int* columnIndices;
    const Distance* weights;
};

struct Worklists {
    Distance* distances;
    Distance* processedDistance;
    unsigned int* lightTag;
    unsigned int* futureDirty;
    unsigned int* inR;
    int* next;
    int* dirtyVertices;
    int* rVertices;
    Control* control;
    unsigned int round;
    unsigned int numNodes;
    Bucket bucket;
    Distance delta;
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

// Return the distance replaced by the successful CAS. Using the value from
// this CAS, rather than a prior load, is essential for detecting bucket changes.
__device__ __forceinline__ bool lowerDistance(Distance* address, Distance candidate,
                                              Distance& previous) {
    auto* bits = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = atomicCAS(bits, 0ULL, 0ULL);
    const auto replacement = static_cast<unsigned long long>(__double_as_longlong(candidate));
    while (true) {
        previous = __longlong_as_double(static_cast<long long>(old));
        if (candidate >= previous) {
            return false;
        }
        const auto expected = old;
        old = atomicCAS(bits, expected, replacement);
        if (old == expected) {
            return true;
        }
    }
}

__device__ __forceinline__ Bucket bucketOf(Distance distance, Distance delta) {
    const double quotient = floor(distance / delta);
    return quotient < BUCKET_LIMIT ? static_cast<Bucket>(quotient) : NO_BUCKET;
}

__device__ __forceinline__ void schedule(Worklists work, int v, Distance distance,
                                         Distance previous) {
    const Bucket bucket = bucketOf(distance, work.delta);
    if (bucket == work.bucket) {
        // One writer reserves an output slot for each vertex in this round.
        if (atomicExch(&work.lightTag[v], work.round) != work.round) {
            work.next[atomicAdd(&work.control->round.nextCount, 1U)] = v;
        }
    } else if (previous == INF || bucket != bucketOf(previous, work.delta)) {
        // A decrease within an already pending future bucket needs no new
        // entry. One staging entry covers all future moves in this phase.
        if (atomicExch(&work.futureDirty[v], 1U) == 0) {
            work.dirtyVertices[atomicAdd(&work.control->dirtyCount, 1U)] = v;
        }
    }
}

template <bool Light>
__device__ __forceinline__ void relaxEdges(DeviceGraph graph, Worklists work,
                                            int u, Distance du) {
    for (int e = graph.rowOffsets[u]; e < graph.rowOffsets[u + 1]; ++e) {
        const Distance weight = graph.weights[e];
        if ((weight <= work.delta) != Light) {
            continue;
        }
        const Distance candidate = du + weight;
        if (isfinite(candidate)) {
            const int v = graph.columnIndices[e];
            Distance previous;
            if (lowerDistance(&work.distances[v], candidate, previous)) {
                schedule(work, v, candidate, previous);
            }
        }
    }
}

__global__ void relaxLightEdges(DeviceGraph graph, Worklists work,
                                const int* vertices, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int u = vertices[i];
        const Distance du = atomicRead(&work.distances[u]);
        if (bucketOf(du, work.delta) != work.bucket || du >= work.processedDistance[u]) {
            continue;
        }
        // Each input list contains at most one entry for u. Other threads
        // may lower its distance, but only this thread updates these fields.
        work.processedDistance[u] = du;
        if (work.inR[u] == 0) {
            work.inR[u] = 1;
            work.rVertices[atomicAdd(&work.control->rCount, 1U)] = u;
        }
        atomicAdd(&work.control->round.expanded, 1U);
        relaxEdges<true>(graph, work, u, du);
    }
}

__global__ void relaxHeavyEdges(DeviceGraph graph, Worklists work, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int u = work.rVertices[i];
        work.inR[u] = 0;
        // The last light expansion used the distance at closure. It also
        // remains stable if rounding allows a heavy edge to lower u now.
        relaxEdges<false>(graph, work, u, work.processedDistance[u]);
    }
}

__global__ void classifyFuture(Worklists work, Bucket* keys, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int u = work.dirtyVertices[i];
        work.futureDirty[u] = 0;
        const Bucket bucket = bucketOf(work.distances[u], work.delta);
        if (bucket == NO_BUCKET) {
            atomicExch(&work.control->bucketOverflow, 1U);
        }
        // A vertex may already have joined the current light closure.
        keys[i] = bucket > work.bucket ? bucket : NO_BUCKET;
    }
}

struct AppendRange {
    unsigned int begin;
    int* destination;
};

// The sorted input is partitioned into contiguous ranges by bucket ID.
__global__ void appendFuture(const int* vertices, unsigned int count,
                             const AppendRange* ranges, int rangeCount) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        int first = 0;
        int end = rangeCount;
        while (end - first > 1) {
            const int middle = first + (end - first) / 2;
            if (ranges[middle].begin <= i) {
                first = middle;
            } else {
                end = middle;
            }
        }
        const AppendRange range = ranges[first];
        range.destination[i - range.begin] = vertices[i];
    }
}

// Holds reusable device storage for grouping future work, plus the host-side
// directory of bucket IDs, sizes and device addresses.
class FutureBuckets {
public:
    void publish(Worklists work, unsigned int count, int blocks, int threads) {
        if (count == 0) {
            return;
        }
        if (count > capacity_) {
            capacity_ = std::max(count, std::min(work.numNodes, 2 * capacity_));
            keys_.allocate(capacity_);
            sortedKeys_.allocate(capacity_);
            sortedVertices_.allocate(capacity_);
            uniqueKeys_.allocate(capacity_);
            lengths_.allocate(capacity_);
            size_t sortBytes = 0;
            size_t encodeBytes = 0;
            const int capacity = static_cast<int>(capacity_);
            CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                nullptr, sortBytes, keys_.get(), sortedKeys_.get(), work.dirtyVertices,
                sortedVertices_.get(), capacity));
            CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(
                nullptr, encodeBytes, sortedKeys_.get(), uniqueKeys_.get(), lengths_.get(),
                &work.control->runCount, capacity));
            scratchBytes_ = std::max(sortBytes, encodeBytes);
            scratch_.allocate(scratchBytes_);
        }

        classifyFuture<<<blocks, threads>>>(work, keys_.get(), count);
        CUDA_CHECK(cudaGetLastError());
        size_t scratchBytes = scratchBytes_;
        CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
            scratch_.get(), scratchBytes, keys_.get(), sortedKeys_.get(), work.dirtyVertices,
            sortedVertices_.get(), static_cast<int>(count)));
        scratchBytes = scratchBytes_;
        CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(
            scratch_.get(), scratchBytes, sortedKeys_.get(), uniqueKeys_.get(), lengths_.get(),
            &work.control->runCount, static_cast<int>(count)));

        Control control{};
        CUDA_CHECK(cudaMemcpy(&control, work.control, sizeof(control), cudaMemcpyDeviceToHost));
        if (control.bucketOverflow != 0) {
            throw std::runtime_error("Distance/delta exceeds the 64-bit bucket index range");
        }
        const size_t groupCount = static_cast<size_t>(control.runCount);
        hostKeys_.resize(groupCount);
        hostLengths_.resize(groupCount);
        CUDA_CHECK(cudaMemcpy(hostKeys_.data(), uniqueKeys_.get(), groupCount * sizeof(Bucket),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hostLengths_.data(), lengths_.get(),
                              groupCount * sizeof(unsigned int), cudaMemcpyDeviceToHost));

        hostRanges_.clear();
        unsigned int begin = 0;
        for (size_t i = 0; i < groupCount && hostKeys_[i] != NO_BUCKET; ++i) {
            BucketList& list = buckets_[hostKeys_[i]];
            const unsigned int added = hostLengths_[i];
            if (added > work.numNodes - list.size) {
                throw std::runtime_error("Bucket worklist exceeds the vertex count");
            }
            storage_.reserve(list, list.size + added, work.numNodes);
            hostRanges_.push_back({begin, list.vertices + list.size});
            begin += added;
            list.size += added;
        }
        if (hostRanges_.empty()) {
            return;
        }
        if (hostRanges_.size() > rangeCapacity_) {
            rangeCapacity_ = std::max(hostRanges_.size(),
                                      std::min(size_t{work.numNodes}, 2 * rangeCapacity_));
            ranges_.allocate(rangeCapacity_);
        }
        CUDA_CHECK(cudaMemcpy(ranges_.get(), hostRanges_.data(),
                              hostRanges_.size() * sizeof(AppendRange), cudaMemcpyHostToDevice));
        appendFuture<<<blocks, threads>>>(sortedVertices_.get(), begin, ranges_.get(),
                                          static_cast<int>(hostRanges_.size()));
        CUDA_CHECK(cudaGetLastError());
    }

    bool takeFirst(Bucket& bucket, BucketList& list) {
        if (buckets_.empty()) {
            return false;
        }
        const auto first = buckets_.begin();
        bucket = first->first;
        list = first->second;
        buckets_.erase(first);
        return true;
    }

    void release(const BucketList& list) { storage_.release(list); }

private:
    BucketStorage storage_;
    std::map<Bucket, BucketList> buckets_;
    unsigned int capacity_ = 0;
    size_t scratchBytes_ = 0;
    size_t rangeCapacity_ = 0;
    DeviceArray<Bucket> keys_, sortedKeys_, uniqueKeys_;
    DeviceArray<int> sortedVertices_;
    DeviceArray<unsigned int> lengths_;
    DeviceArray<unsigned char> scratch_;
    DeviceArray<AppendRange> ranges_;
    std::vector<Bucket> hostKeys_;
    std::vector<unsigned int> hostLengths_;
    std::vector<AppendRange> hostRanges_;
};

struct Result {
    unsigned long long completedBuckets = 0;
    unsigned long long lightRounds = 0;
    std::chrono::steady_clock::time_point endTime;
};

void prepareRound(Worklists& work) {
    if (++work.round == 0) {
        CUDA_CHECK(cudaMemsetAsync(work.lightTag, 0,
                                   size_t{work.numNodes} * sizeof(unsigned int)));
        ++work.round;
    }
    CUDA_CHECK(cudaMemsetAsync(&work.control->round, 0, sizeof(RoundCounts)));
}

Result runDeltaStepping(DeviceGraph graph, Worklists work, int* frontierA, int* frontierB,
                        int blocks, int threads, FutureBuckets& buckets) {
    Result result;
    BucketList input{frontierA, 1, 0};
    do {
        const int* current = input.vertices;
        work.next = frontierB;
        unsigned int count = input.size;
        Control control{};
        bool expandedBucket = false;

        do {
            while (count != 0) {
                prepareRound(work);
                relaxLightEdges<<<blocks, threads>>>(graph, work, current, count);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(&control, work.control, sizeof(control),
                                      cudaMemcpyDeviceToHost));
                if (control.round.expanded != 0) {
                    ++result.lightRounds;
                    expandedBucket = true;
                }
                count = control.round.nextCount;
                current = work.next;
                work.next = work.next == frontierA ? frontierB : frontierA;
            }

            if (control.rCount != 0) {
                prepareRound(work);
                relaxHeavyEdges<<<blocks, threads>>>(graph, work, control.rCount);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemsetAsync(&work.control->rCount, 0, sizeof(unsigned int)));
                CUDA_CHECK(cudaMemcpy(&control, work.control, sizeof(control),
                                      cudaMemcpyDeviceToHost));
                count = control.round.nextCount;
                current = work.next;
                work.next = work.next == frontierA ? frontierB : frontierA;
            }
            // With double rounding, a heavy edge can still land in this
            // bucket. Close that work before advancing the bucket ID.
        } while (count != 0);

        if (expandedBucket) {
            ++result.completedBuckets;
        }
        if (input.capacity != 0) {
            buckets.release(input);
        }
        buckets.publish(work, control.dirtyCount, blocks, threads);
        CUDA_CHECK(cudaMemsetAsync(work.control, 0, sizeof(Control)));
    } while (buckets.takeFirst(work.bucket, input));

    CUDA_CHECK(cudaDeviceSynchronize());
    result.endTime = std::chrono::steady_clock::now();
    return result;
}

unsigned long long parseUnsigned(const char* value, const char* argumentName) {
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

Distance parsePositiveDouble(const char* value, const char* argumentName) {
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

int main(int argc, char** argv) {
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
        DeviceArray<unsigned int> dLightTag(graph.numNodes);
        DeviceArray<unsigned int> dFutureDirty(graph.numNodes);
        DeviceArray<unsigned int> dInR(graph.numNodes);
        DeviceArray<int> dFrontierA(graph.numNodes);
        DeviceArray<int> dFrontierB(graph.numNodes);
        DeviceArray<int> dDirtyVertices(graph.numNodes);
        DeviceArray<int> dRVertices(graph.numNodes);
        DeviceArray<Control> dControl(1);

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
        CUDA_CHECK(cudaMemcpy(dFrontierA.get(), &source, sizeof(source), cudaMemcpyHostToDevice));
        const size_t tagBytes = static_cast<size_t>(graph.numNodes) * sizeof(unsigned int);
        CUDA_CHECK(cudaMemsetAsync(dLightTag.get(), 0, tagBytes));
        CUDA_CHECK(cudaMemsetAsync(dFutureDirty.get(), 0, tagBytes));
        CUDA_CHECK(cudaMemsetAsync(dInR.get(), 0, tagBytes));
        CUDA_CHECK(cudaMemsetAsync(dControl.get(), 0, sizeof(Control)));
        CUDA_CHECK(cudaDeviceSynchronize());

        const DeviceGraph deviceGraph{dRowOffsets.get(), dColumnIndices.get(), dWeights.get()};
        const Worklists work{dDistances.get(), dProcessedDistance.get(), dLightTag.get(),
                             dFutureDirty.get(), dInR.get(), nullptr, dDirtyVertices.get(),
                             dRVertices.get(), dControl.get(), 0,
                             static_cast<unsigned int>(graph.numNodes), 0, delta};
        FutureBuckets buckets;
        const auto startTime = std::chrono::steady_clock::now();
        const Result result = runDeltaStepping(deviceGraph, work, dFrontierA.get(),
                                               dFrontierB.get(), numBlocks, numThreads, buckets);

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
            std::chrono::duration<double, std::milli>(result.endTime - startTime).count();
        std::cerr << "Nodes: " << graph.numNodes << ", CSR arcs: " << graph.numEdges << '\n'
                  << "Graph: " << (graph.directed ? "directed" : "undirected") << '\n'
                  << "Source: " << source << ", delta: " << delta << '\n'
                  << "Blocks: " << numBlocks << ", threads per block: " << numThreads << '\n'
                  << "Completed buckets: " << result.completedBuckets << '\n'
                  << "Light relaxation rounds: " << result.lightRounds << '\n'
                  << "Processing time (ms): " << elapsedMs << '\n';

    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
