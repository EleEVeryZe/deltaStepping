// CUDA Near-Far SSSP with block-local propagation and batched publication.

#include "delta-stepping-common.cuh"

#include <string_view>

namespace {

using namespace delta_stepping;

struct LocalOptions {
    unsigned int maxRounds = 4;
    unsigned int nearCapacity = 256;
    unsigned int farCapacity = 256;
};

struct LaunchResult {
    unsigned long long expandedRounds;
    unsigned int nearCount;
};

struct MlqControl {
    Bucket nextInterval;
    LaunchResult launch;
    unsigned int farCount;
    unsigned int outOfRange;
    unsigned int capacityExceeded;
};

struct MlqState {
    Distance* distances;
    Distance* processedDistance;
    unsigned int* globalNearStamp;
    unsigned int* inFar;
    MlqControl* control;
    unsigned int capacity;
    Distance delta;
};

struct LocalControl {
    unsigned int nearCount[2];
    unsigned int farCount;
    unsigned int expanded;
    unsigned int publishOffset;
};

constexpr unsigned int INVALID_OFFSET = UINT_MAX;

__device__ unsigned int reserveGlobal(MlqState state, unsigned int* count, unsigned int size) {
    const unsigned int offset = atomicAdd(count, size);
    if (offset > state.capacity || size > state.capacity - offset) {
        atomicExch(&state.control->capacityExceeded, 1U);
        return INVALID_OFFSET;
    }
    return offset;
}

__device__ void appendGlobal(MlqState state, int* queue, unsigned int* count, int vertex) {
    const unsigned int offset = reserveGlobal(state, count, 1);
    if (offset != INVALID_OFFSET) {
        queue[offset] = vertex;
    }
}

// On a full queue, undo the reservation before falling back to global memory.
// The count can temporarily exceed capacity by at most the number of producers.
__device__ bool tryAppendLocal(int* queue, unsigned int* count, unsigned int capacity,
                               int vertex) {
    if (capacity == 0) {
        return false;
    }
    const unsigned int offset = atomicAdd(count, 1U);
    if (offset < capacity) {
        queue[offset] = vertex;
        return true;
    }
    atomicSub(count, 1U);
    return false;
}

__device__ bool claimGlobalNear(MlqState state, int vertex, unsigned int stamp) {
    // The mark lives until the end of the launch. Local entries never set it
    // unless they leave the block and are published for the next launch.
    return atomicExch(&state.globalNearStamp[vertex], stamp) != stamp;
}

// Called uniformly by the entire block with the same count.
__device__ void publishBatch(MlqState state, const int* local, unsigned int count,
                             int* global, unsigned int* globalCount, LocalControl& counters) {
    if (count == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        counters.publishOffset = reserveGlobal(state, globalCount, count);
    }
    __syncthreads();
    const unsigned int offset = counters.publishOffset;
    if (offset != INVALID_OFFSET) {
        for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
            global[offset + i] = local[i];
        }
    }
    __syncthreads();
}

__device__ void expandLocal(DeviceGraph graph, MlqState state, int u, Bucket interval,
                            unsigned int stamp, LocalOptions options,
                            int* localNearWrite, unsigned int* nearWriteCount,
                            int* localFar, LocalControl& counters,
                            int* globalNearWrite, int* globalFar) {
    const Distance du = atomicRead(&state.distances[u]);
    if (du == INF || du >= atomicRead(&state.processedDistance[u]) ||
        getBucket(du, state.delta) > interval ||
        !atomicMinDouble(&state.processedDistance[u], du)) {
        return;
    }
    atomicExch(&counters.expanded, 1U);

    for (int e = graph.rowOffsets[u]; e < graph.rowOffsets[u + 1]; ++e) {
        const int v = graph.columnIndices[e];
        const Bucket destination = relaxDistance(&state.distances[v], du + graph.weights[e],
                                                  state.delta, &state.control->outOfRange);
        if (destination == NO_BUCKET) {
            continue;
        }
        if (destination <= interval) {
            if (!tryAppendLocal(localNearWrite, nearWriteCount, options.nearCapacity, v) &&
                claimGlobalNear(state, v, stamp)) {
                appendGlobal(state, globalNearWrite, &state.control->launch.nearCount, v);
            }
        } else if (atomicExch(&state.inFar[v], 1U) == 0 &&
                   !tryAppendLocal(localFar, &counters.farCount, options.farCapacity, v)) {
            appendGlobal(state, globalFar, &state.control->farCount, v);
        }
    }
}

__global__ void relaxHierarchical(DeviceGraph graph, MlqState state, const int* globalNearRead,
                                  unsigned int globalNearCount, int* globalNearWrite,
                                  int* globalFar, Bucket interval, unsigned int stamp,
                                  LocalOptions options) {
    extern __shared__ int queueStorage[];
    __shared__ LocalControl counters;
    int* const nearQueues[] = {queueStorage, queueStorage + options.nearCapacity};
    int* const localFar = queueStorage + 2 * options.nearCapacity;
    unsigned long long expandedRounds = 0;

    // Consecutive batches are assigned cyclically by block index.
    const size_t batchStride = size_t{gridDim.x} * options.nearCapacity;
    for (size_t begin = size_t{blockIdx.x} * options.nearCapacity;
         begin < globalNearCount; begin += batchStride) {
        const unsigned int remaining = globalNearCount - static_cast<unsigned int>(begin);
        const unsigned int batchCount = min(remaining, options.nearCapacity);
        if (threadIdx.x == 0) {
            counters.nearCount[0] = batchCount;
            counters.nearCount[1] = 0;
            counters.farCount = 0;
            counters.expanded = 0;
        }
        for (unsigned int i = threadIdx.x; i < batchCount; i += blockDim.x) {
            nearQueues[0][i] = globalNearRead[begin + i];
        }
        __syncthreads();

        unsigned int readIndex = 0;
        for (unsigned int round = 0;
             round < options.maxRounds && counters.nearCount[readIndex] != 0; ++round) {
            const unsigned int writeIndex = 1 - readIndex;
            const unsigned int readCount = counters.nearCount[readIndex];
            for (unsigned int i = threadIdx.x; i < readCount; i += blockDim.x) {
                expandLocal(graph, state, nearQueues[readIndex][i], interval, stamp, options,
                            nearQueues[writeIndex], &counters.nearCount[writeIndex],
                            localFar, counters, globalNearWrite, globalFar);
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                expandedRounds += counters.expanded;
                counters.expanded = 0;
                counters.nearCount[readIndex] = 0;
            }
            const unsigned int bufferedFar = counters.farCount;
            if (bufferedFar != 0 && bufferedFar == options.farCapacity) {
                publishBatch(state, localFar, bufferedFar, globalFar,
                             &state.control->farCount, counters);
                if (threadIdx.x == 0) {
                    counters.farCount = 0;
                }
            }
            readIndex = writeIndex;
            __syncthreads();
        }

        // Stage only the successful global claims in the now empty near buffer.
        // This keeps GNW bounded by V even when multiple blocks queue a vertex.
        const unsigned int pendingNear = counters.nearCount[readIndex];
        if (pendingNear != 0) {
            const unsigned int spareIndex = 1 - readIndex;
            for (unsigned int i = threadIdx.x; i < pendingNear; i += blockDim.x) {
                const int vertex = nearQueues[readIndex][i];
                if (claimGlobalNear(state, vertex, stamp)) {
                    const unsigned int slot = atomicAdd(&counters.nearCount[spareIndex], 1U);
                    nearQueues[spareIndex][slot] = vertex;
                }
            }
            __syncthreads();
            publishBatch(state, nearQueues[spareIndex], counters.nearCount[spareIndex],
                         globalNearWrite, &state.control->launch.nearCount, counters);
        }
        publishBatch(state, localFar, counters.farCount, globalFar,
                     &state.control->farCount, counters);
        __syncthreads();
    }

    if (threadIdx.x == 0 && expandedRounds != 0) {
        atomicAdd(&state.control->launch.expandedRounds, expandedRounds);
    }
}

// As in the baseline, the Far phases run after the Near closure, with
// stable distances and no concurrent queue writers.
__device__ Bucket pendingInterval(MlqState state, int vertex) {
    const Distance du = state.distances[vertex];
    return du < state.processedDistance[vertex] ? getBucket(du, state.delta) : NO_BUCKET;
}

__global__ void findNextThreshold(MlqState state, const int* far, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const Bucket interval = pendingInterval(state, far[i]);
        if (interval != NO_BUCKET) {
            atomicMin(&state.control->nextInterval, interval);
        }
    }
}

__global__ void partitionFar(MlqState state, const int* far, unsigned int count,
                             int* near, int* nextFar, Bucket interval) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int vertex = far[i];
        const Bucket pending = pendingInterval(state, vertex);
        if (pending != NO_BUCKET && pending > interval) {
            appendGlobal(state, nextFar, &state.control->farCount, vertex);
            continue;
        }

        state.inFar[vertex] = 0;
        if (pending != NO_BUCKET) {
            appendGlobal(state, near, &state.control->launch.nearCount, vertex);
        }
    }
}

size_t configureSharedMemory(LocalOptions options) {
    const size_t bytes = (2 * size_t{options.nearCapacity} + options.farCapacity) * sizeof(int);
    cudaDeviceProp device{};
    cudaFuncAttributes kernel{};
    int deviceId = 0;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&device, deviceId));
    CUDA_CHECK(cudaFuncGetAttributes(&kernel, relaxHierarchical));
    const size_t limit = std::max(device.sharedMemPerBlock, device.sharedMemPerBlockOptin);
    if (kernel.sharedSizeBytes > limit || bytes > limit - kernel.sharedSizeBytes) {
        throw std::runtime_error("Local queue capacities exceed the GPU's shared memory limit per block");
    }
    if (bytes > static_cast<size_t>(kernel.maxDynamicSharedSizeBytes) ||
        bytes + kernel.sharedSizeBytes > device.sharedMemPerBlock) {
        CUDA_CHECK(cudaFuncSetAttribute(relaxHierarchical, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       static_cast<int>(bytes)));
    }
    return bytes;
}

struct MlqMetrics : Metrics {
    unsigned long long globalRelaxationLaunches = 0;
};

void writeAdditionalMetrics(const MlqMetrics& metrics) {
    std::cerr << "Global relaxation launches: " << metrics.globalRelaxationLaunches << '\n';
}

class MlqSolver {
public:
    static constexpr const char* intervalMetric = "Completed distance intervals";
    static constexpr const char* roundMetric = "Local expansion rounds";

    MlqSolver(const CSRGraph& graph, int source, LocalOptions options)
        : options_(options), sharedBytes_(configureSharedMemory(options)),
          nearFirst_(graph.numNodes), nearSecond_(graph.numNodes),
          farFirst_(graph.numNodes), farSecond_(graph.numNodes),
          nearStamp_(graph.numNodes), inFar_(graph.numNodes), control_(1) {
        const size_t flagBytes = size_t(graph.numNodes) * sizeof(unsigned int);
        CUDA_CHECK(cudaMemsetAsync(nearStamp_.get(), 0, flagBytes));
        CUDA_CHECK(cudaMemsetAsync(inFar_.get(), 0, flagBytes));
        CUDA_CHECK(cudaMemsetAsync(control_.get(), 0, sizeof(MlqControl)));
        CUDA_CHECK(cudaMemcpy(nearFirst_.get(), &source, sizeof(source), cudaMemcpyHostToDevice));
    }

    MlqMetrics run(DeviceGraph graph, Distance* distances, Distance* processedDistance,
                   Distance delta, int numBlocks, int numThreads) {
        MlqControl* const control = control_.get();
        const auto capacity = static_cast<unsigned int>(graph.numNodes);
        const MlqState state{distances, processedDistance, nearStamp_.get(), inFar_.get(),
                             control, capacity, delta};

        int* globalNearRead = nearFirst_.get();
        int* globalNearWrite = nearSecond_.get();
        int* globalFar = farFirst_.get();
        int* nextFar = farSecond_.get();
        unsigned int nearCount = 1;
        unsigned int stamp = 0;
        Bucket interval = 0;
        MlqControl status{};
        MlqMetrics metrics;

        while (true) {
            bool expandedInterval = false;
            while (nearCount != 0) {
                if (++stamp == 0) {
                    CUDA_CHECK(cudaMemsetAsync(state.globalNearStamp, 0,
                                               size_t{capacity} * sizeof(unsigned int)));
                    ++stamp;
                }
                CUDA_CHECK(cudaMemsetAsync(&control->launch, 0, sizeof(LaunchResult)));
                relaxHierarchical<<<numBlocks, numThreads, sharedBytes_>>>(
                    graph, state, globalNearRead, nearCount, globalNearWrite, globalFar,
                    interval, stamp, options_);
                CUDA_CHECK(cudaGetLastError());
                status = readControl();
                ++metrics.globalRelaxationLaunches;
                metrics.expansionRounds += status.launch.expandedRounds;
                expandedInterval |= status.launch.expandedRounds != 0;
                std::swap(globalNearRead, globalNearWrite);
                nearCount = status.launch.nearCount;
            }

            if (expandedInterval) {
                ++metrics.completedIntervals;
            }
            const unsigned int farCount = status.farCount;
            if (farCount == 0) {
                break;
            }

            CUDA_CHECK(cudaMemsetAsync(&control->nextInterval, 0xFF, sizeof(Bucket)));
            findNextThreshold<<<numBlocks, numThreads>>>(state, globalFar, farCount);
            CUDA_CHECK(cudaGetLastError());
            status = readControl();
            if (status.nextInterval == NO_BUCKET) {
                break;
            }
            if (status.nextInterval <= interval) {
                throw std::runtime_error("Near-Far MLQ interval did not advance");
            }
            interval = status.nextInterval;

            CUDA_CHECK(cudaMemsetAsync(&control->launch, 0, sizeof(LaunchResult)));
            CUDA_CHECK(cudaMemsetAsync(&control->farCount, 0, sizeof(unsigned int)));
            partitionFar<<<numBlocks, numThreads>>>(state, globalFar, farCount, globalNearRead,
                                                    nextFar, interval);
            CUDA_CHECK(cudaGetLastError());
            status = readControl();
            nearCount = status.launch.nearCount;
            if (nearCount == 0) {
                throw std::runtime_error("Near-Far MLQ partition did not produce pending Near work");
            }
            std::swap(globalFar, nextFar);
        }

        checkBucketRange(status.outOfRange);
        return metrics;
    }

private:
    MlqControl readControl() const {
        MlqControl status{};
        CUDA_CHECK(cudaMemcpy(&status, control_.get(), sizeof(status), cudaMemcpyDeviceToHost));
        if (status.capacityExceeded != 0) {
            throw std::runtime_error("Near-Far MLQ global worklist capacity exceeded");
        }
        return status;
    }

    LocalOptions options_;
    size_t sharedBytes_;
    DeviceArray<int> nearFirst_;
    DeviceArray<int> nearSecond_;
    DeviceArray<int> farFirst_;
    DeviceArray<int> farSecond_;
    DeviceArray<unsigned int> nearStamp_;
    DeviceArray<unsigned int> inFar_;
    DeviceArray<MlqControl> control_;
};

int usage(const char* executable) {
    std::cerr << "Usage: " << executable << " graph source delta numBlocks numThreads"
              << " [--directed|--undirected] [output.txt]"
              << " [--max-local-rounds N] [--local-near-capacity N] [--local-far-capacity N]\n";
    return EXIT_FAILURE;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        return usage(argv[0]);
    }

    try {
        LocalOptions options;
        std::vector<char*> args(argv, argv + 6);
        for (int i = 6; i < argc; ++i) {
            const std::string_view argument(argv[i]);
            const size_t separator = argument.find('=');
            const std::string_view name = argument.substr(0, separator);
            unsigned int* target = nullptr;
            if (name == "--max-local-rounds") {
                target = &options.maxRounds;
            } else if (name == "--local-near-capacity") {
                target = &options.nearCapacity;
            } else if (name == "--local-far-capacity") {
                target = &options.farCapacity;
            } else {
                args.push_back(argv[i]);
                continue;
            }

            const std::string label(name);
            const char* value = nullptr;
            if (separator != std::string_view::npos) {
                value = argv[i] + separator + 1;
            } else if (i + 1 < argc) {
                value = argv[++i];
            }
            if (!value) {
                throw std::runtime_error("Missing value for " + label);
            }
            const auto parsed = parseUnsigned(value, label.c_str());
            if (parsed > UINT_MAX || (parsed == 0 && target != &options.farCapacity)) {
                throw std::runtime_error("Value out of range for " + label);
            }
            *target = static_cast<unsigned int>(parsed);
        }

        if (args.size() > 8) {
            return usage(argv[0]);
        }
        return delta_stepping::ssspMain<MlqSolver>(static_cast<int>(args.size()), args.data(),
                                                 options);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
