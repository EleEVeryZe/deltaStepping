// CUDA Near-Far SSSP with two distance sets and a fixed interval width.

#include "delta-stepping-common.cuh"

#include <utility>

namespace {

using namespace delta_stepping;

struct RoundResult {
    unsigned int nearCount;
    unsigned int expanded;
};

struct NearFarControl {
    Bucket nextInterval;
    RoundResult round;
    unsigned int farCount;
    unsigned int outOfRange;
    unsigned int capacityExceeded;
};

struct NearFarState {
    Distance* distances;
    Distance* processedDistance;
    unsigned int* nearStamp;
    unsigned int* inFar;
    NearFarControl* control;
    unsigned int capacity;
    Distance delta;
};

__device__ void appendVertex(int* queue, unsigned int* count, NearFarState state, int vertex) {
    const unsigned int slot = atomicAdd(count, 1U);
    if (slot < state.capacity) {
        queue[slot] = vertex;
    } else {
        atomicExch(&state.control->capacityExceeded, 1U);
    }
}

__global__ void relaxEdges(DeviceGraph graph, NearFarState state, const int* nearCurrent,
                           unsigned int count, int* nearNext, int* far, Bucket interval,
                           unsigned int stamp) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int u = nearCurrent[i];
        const Distance du = atomicRead(&state.distances[u]);
        // Compare interval IDs to implement d < (interval + 1) * delta
        // without rounding the upper endpoint back to the current distance.
        if (du == INF || du >= atomicRead(&state.processedDistance[u]) ||
            getBucket(du, state.delta) > interval ||
            !atomicMinDouble(&state.processedDistance[u], du)) {
            continue;
        }
        atomicExch(&state.control->round.expanded, 1U);

        for (int e = graph.rowOffsets[u]; e < graph.rowOffsets[u + 1]; ++e) {
            const int v = graph.columnIndices[e];
            const Distance candidate = du + graph.weights[e];
            const Bucket destination = relaxDistance(&state.distances[v], candidate, state.delta,
                                                      &state.control->outOfRange);
            if (destination == NO_BUCKET) {
                continue;
            }
            if (destination <= interval) {
                // One output record suffices for all improvements in this
                // round. The next kernel will read the latest distance.
                if (atomicExch(&state.nearStamp[v], stamp) != stamp) {
                    appendVertex(nearNext, &state.control->round.nearCount, state, v);
                }
            } else if (atomicExch(&state.inFar[v], 1U) == 0) {
                // A Far record stays until partition, even if a later
                // improvement also puts this vertex in Near.
                appendVertex(far, &state.control->farCount, state, v);
            }
        }
    }
}

// Both Far kernels run with stable distances and no concurrent queue writers.
__device__ Bucket pendingInterval(NearFarState state, int vertex) {
    const Distance du = state.distances[vertex];
    return du < state.processedDistance[vertex] ? getBucket(du, state.delta) : NO_BUCKET;
}

__global__ void findNextThreshold(NearFarState state, const int* far, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const Bucket interval = pendingInterval(state, far[i]);
        if (interval != NO_BUCKET) {
            atomicMin(&state.control->nextInterval, interval);
        }
    }
}

__global__ void partitionFar(NearFarState state, const int* far, unsigned int count,
                             int* near, int* nextFar, Bucket interval) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int vertex = far[i];
        const Bucket pending = pendingInterval(state, vertex);
        if (pending != NO_BUCKET && pending > interval) {
            appendVertex(nextFar, &state.control->farCount, state, vertex);
            continue;
        }

        // Far has unique vertices and relaxations are paused. Clearing a flag
        // here cannot undo an insertion from a concurrent relaxation.
        state.inFar[vertex] = 0;
        if (pending != NO_BUCKET) {
            appendVertex(near, &state.control->round.nearCount, state, vertex);
        }
    }
}

class NearFarSolver {
public:
    static constexpr const char* intervalMetric = "Completed distance intervals";
    static constexpr const char* roundMetric = "Expansion rounds";

    NearFarSolver(const CSRGraph& graph, int source)
        : nearFirst_(graph.numNodes), nearSecond_(graph.numNodes),
          farFirst_(graph.numNodes), farSecond_(graph.numNodes),
          nearStamp_(graph.numNodes), inFar_(graph.numNodes), control_(1) {
        const size_t flagBytes = size_t(graph.numNodes) * sizeof(unsigned int);
        CUDA_CHECK(cudaMemsetAsync(nearStamp_.get(), 0, flagBytes));
        CUDA_CHECK(cudaMemsetAsync(inFar_.get(), 0, flagBytes));
        CUDA_CHECK(cudaMemsetAsync(control_.get(), 0, sizeof(NearFarControl)));
        CUDA_CHECK(cudaMemcpy(nearFirst_.get(), &source, sizeof(source), cudaMemcpyHostToDevice));
    }

    Metrics run(DeviceGraph graph, Distance* distances, Distance* processedDistance,
                Distance delta, int numBlocks, int numThreads) {
        NearFarControl* const control = control_.get();
        const auto capacity = static_cast<unsigned int>(graph.numNodes);
        const NearFarState state{distances, processedDistance, nearStamp_.get(), inFar_.get(),
                                 control, capacity, delta};

        int* nearCurrent = nearFirst_.get();
        int* nearNext = nearSecond_.get();
        int* far = farFirst_.get();
        int* nextFar = farSecond_.get();
        unsigned int nearCount = 1;
        unsigned int stamp = 0;
        Bucket interval = 0;  // The first upper threshold is delta.
        NearFarControl status{};
        Metrics metrics;

        while (true) {
            bool expandedInterval = false;
            while (nearCount != 0) {
                if (++stamp == 0) {
                    CUDA_CHECK(cudaMemsetAsync(state.nearStamp, 0,
                                               size_t{capacity} * sizeof(unsigned int)));
                    ++stamp;
                }

                CUDA_CHECK(cudaMemsetAsync(&control->round, 0, sizeof(RoundResult)));
                relaxEdges<<<numBlocks, numThreads>>>(graph, state, nearCurrent, nearCount,
                                                      nearNext, far, interval, stamp);
                CUDA_CHECK(cudaGetLastError());
                status = readControl();
                if (status.round.expanded != 0) {
                    ++metrics.expansionRounds;
                    expandedInterval = true;
                }
                std::swap(nearCurrent, nearNext);
                nearCount = status.round.nearCount;
            }

            if (expandedInterval) {
                ++metrics.completedIntervals;
            }
            const unsigned int farCount = status.farCount;
            if (farCount == 0) {
                break;
            }

            CUDA_CHECK(cudaMemsetAsync(&control->nextInterval, 0xFF, sizeof(Bucket)));
            findNextThreshold<<<numBlocks, numThreads>>>(state, far, farCount);
            CUDA_CHECK(cudaGetLastError());
            status = readControl();
            if (status.nextInterval == NO_BUCKET) {
                break;
            }
            if (status.nextInterval <= interval) {
                throw std::runtime_error("Near-Far interval did not advance");
            }
            interval = status.nextInterval;

            CUDA_CHECK(cudaMemsetAsync(&control->round, 0, sizeof(RoundResult)));
            CUDA_CHECK(cudaMemsetAsync(&control->farCount, 0, sizeof(unsigned int)));
            partitionFar<<<numBlocks, numThreads>>>(state, far, farCount, nearCurrent,
                                                    nextFar, interval);
            CUDA_CHECK(cudaGetLastError());
            status = readControl();
            nearCount = status.round.nearCount;
            if (nearCount == 0) {
                throw std::runtime_error("Near-Far partition did not produce pending Near work");
            }
            std::swap(far, nextFar);
        }

        checkBucketRange(status.outOfRange);
        return metrics;
    }

private:
    NearFarControl readControl() const {
        NearFarControl status{};
        CUDA_CHECK(cudaMemcpy(&status, control_.get(), sizeof(status), cudaMemcpyDeviceToHost));
        if (status.capacityExceeded != 0) {
            throw std::runtime_error("Near-Far worklist capacity exceeded");
        }
        return status;
    }

    DeviceArray<int> nearFirst_;
    DeviceArray<int> nearSecond_;
    DeviceArray<int> farFirst_;
    DeviceArray<int> farSecond_;
    DeviceArray<unsigned int> nearStamp_;
    DeviceArray<unsigned int> inFar_;
    DeviceArray<NearFarControl> control_;
};

}  // namespace

int main(int argc, char** argv) {
    return delta_stepping::ssspMain<NearFarSolver>(argc, argv);
}
