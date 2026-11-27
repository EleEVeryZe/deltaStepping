// CUDA Delta-stepping with explicitly indexed bucket entries in a shared arena.

#include "delta-stepping-common.cuh"

#include <cuda/atomic>

namespace {

using namespace delta_stepping;

using Ordinal = unsigned long long;
constexpr Bucket VACANT_ENTRY = NO_BUCKET;
constexpr Bucket CONSUMED_ENTRY = NO_BUCKET - 1;
constexpr unsigned int NO_SLOT = UINT_MAX;

struct BucketArena {
    Bucket* bucketIds;
    Ordinal* bucketSizes;
    unsigned int* occupiedSlots;
    Bucket* entryKeys;
    int* entryVertices;
    unsigned int bucketCapacity;
    unsigned int entryCapacity;
};

// Linear probing uses a mixed key because adjacent bucket IDs and consecutive
// entry ordinals have different high and low bits.
__host__ __device__ unsigned int hashSlot(Bucket key, unsigned int capacity) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return static_cast<unsigned int>(key) & (capacity - 1);
}

__host__ __device__ constexpr unsigned int liveLimit(unsigned int capacity) {
    return capacity - capacity / 4;
}

__host__ __device__ constexpr Bucket entryKey(unsigned int bucketSlot, Ordinal ordinal) {
    return (static_cast<Bucket>(bucketSlot) << 32) | ordinal;
}

__device__ void reportFailure(Control* control, BucketFailure failure) {
    atomicCAS(&control->failure, 0U, static_cast<unsigned int>(failure));
}

// A bucket ID remains in the directory after consumption. This lets concurrent
// inserters claim the first vacant slot without deleting or rehashing keys.
__device__ unsigned int getOrCreateBucket(BucketArena arena, Control* control, Bucket id) {
    unsigned int slot = hashSlot(id, arena.bucketCapacity);
    for (unsigned int i = 0; i < arena.bucketCapacity; ++i) {
        const Bucket old = atomicCAS(&arena.bucketIds[slot], NO_BUCKET, id);
        if (old == id) {
            return slot;
        }
        if (old == NO_BUCKET) {
            const auto index = atomicAdd(&control->bucketCount, 1U);
            if (index >= liveLimit(arena.bucketCapacity)) {
                reportFailure(control, DIRECTORY_FULL);
                return NO_SLOT;
            }
            arena.occupiedSlots[index] = slot;
            return slot;
        }
        if (atomicAdd(&control->failure, 0U) != 0) {
            return NO_SLOT;
        }
        slot = (slot + 1) & (arena.bucketCapacity - 1);
    }
    reportFailure(control, DIRECTORY_FULL);
    return NO_SLOT;
}

__device__ void insertEntry(BucketArena arena, Control* control, Bucket key, int vertex) {
    if (atomicAdd(&control->entryCount, 1U) >= liveLimit(arena.entryCapacity)) {
        atomicSub(&control->entryCount, 1U);
        reportFailure(control, ARENA_FULL);
        return;
    }

    unsigned int slot = hashSlot(key, arena.entryCapacity);
    for (unsigned int i = 0; i < arena.entryCapacity; ++i) {
        cuda::atomic_ref<Bucket, cuda::thread_scope_device> stored(arena.entryKeys[slot]);
        Bucket old = stored.load(cuda::memory_order_relaxed);
        if ((old == VACANT_ENTRY || old == CONSUMED_ENTRY) &&
            stored.compare_exchange_strong(old, key, cuda::memory_order_acquire,
                                            cuda::memory_order_relaxed)) {
            // A reuse acquires the old consumer's release of this slot. This
            // payload is first read by a subsequent kernel.
            arena.entryVertices[slot] = vertex;
            return;
        }
        slot = (slot + 1) & (arena.entryCapacity - 1);
    }
    atomicSub(&control->entryCount, 1U);
    reportFailure(control, ARENA_FULL);
}

struct ExplicitInsert {
    BucketArena arena;
    DeviceState state;
    unsigned int currentSlot;

    __device__ void operator()(Bucket bucket, int vertex) const {
        unsigned int slot = currentSlot;
        Ordinal* end = &state.control->end;
        if (bucket != state.bucket) {
            slot = getOrCreateBucket(arena, state.control, bucket);
            if (slot == NO_SLOT) {
                return;
            }
            end = &arena.bucketSizes[slot];
        }

        const Ordinal ordinal = atomicAdd(end, 1ULL);
        if (ordinal > UINT_MAX) {
            reportFailure(state.control, ORDINAL_OVERFLOW);
            return;
        }
        // Even two decreases into the same bucket receive distinct entries.
        insertEntry(arena, state.control, entryKey(slot, ordinal), vertex);
    }
};

__device__ int takeEntry(BucketArena arena, Control* control, Bucket key) {
    unsigned int slot = hashSlot(key, arena.entryCapacity);
    for (unsigned int i = 0; i < arena.entryCapacity; ++i) {
        cuda::atomic_ref<Bucket, cuda::thread_scope_device> stored(arena.entryKeys[slot]);
        const Bucket old = stored.load(cuda::memory_order_relaxed);
        if (old == key) {
            const int vertex = arena.entryVertices[slot];
            // Keep the probe chain intact and finish the read before reuse.
            stored.store(CONSUMED_ENTRY, cuda::memory_order_release);
            atomicSub(&control->entryCount, 1U);
            return vertex;
        }
        if (old == VACANT_ENTRY) {
            break;
        }
        slot = (slot + 1) & (arena.entryCapacity - 1);
    }
    reportFailure(control, MISSING_BUCKET_ENTRY);
    return -1;
}

__global__ void relaxLightEdges(DeviceGraph graph, DeviceState state, BucketArena arena,
                                unsigned int currentSlot, Ordinal begin, Ordinal end,
                                int* rVertices) {
    const ExplicitInsert insert{arena, state, currentSlot};
    // A round only takes the ordinals present at launch. Inserts append beyond
    // end, even when they reuse the physical storage of a consumed entry.
    for (size_t i = begin + threadIndex(); i < end; i += gridStride()) {
        const int u = takeEntry(arena, state.control, entryKey(currentSlot, i));
        Distance du;
        if (u < 0 || !claimExpansion(state, u, du)) {
            continue;
        }
        if (atomicExch(&state.inR[u], 1U) == 0) {
            rVertices[atomicAdd(&state.control->rCount, 1U)] = u;
        }
        atomicExch(&state.control->expanded, 1U);
        relaxEdges<true>(graph, state, u, du, insert);
    }
}

__global__ void relaxHeavyEdges(DeviceGraph graph, DeviceState state, BucketArena arena,
                                unsigned int currentSlot, const int* rVertices,
                                unsigned int count) {
    const ExplicitInsert insert{arena, state, currentSlot};
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const int u = rVertices[i];
        state.inR[u] = 0;
        relaxEdges<false>(graph, state, u, state.processedDistance[u], insert);
    }
}

__global__ void findNextBucket(DeviceState state, BucketArena arena, unsigned int count) {
    for (size_t i = threadIndex(); i < count; i += gridStride()) {
        const Bucket bucket = arena.bucketIds[arena.occupiedSlots[i]];
        // Every future ID in the directory has received at least one entry.
        if (bucket > state.bucket) {
            atomicMin(&state.control->nextBucket, bucket);
        }
    }
}

// Resolve the selected ID after the minimum is known. The host receives its
// slot and initial frontier end with the other control scalars.
__global__ void selectBucket(Control* control, BucketArena arena) {
    if (threadIndex() != 0 || control->nextBucket == NO_BUCKET) {
        return;
    }
    const Bucket id = control->nextBucket;
    unsigned int slot = hashSlot(id, arena.bucketCapacity);
    for (unsigned int i = 0; i < arena.bucketCapacity; ++i) {
        if (arena.bucketIds[slot] == id) {
            control->currentSlot = slot;
            control->end = arena.bucketSizes[slot];
            return;
        }
        slot = (slot + 1) & (arena.bucketCapacity - 1);
    }
    reportFailure(control, MISSING_BUCKET_ENTRY);
}

unsigned int tableCapacity(size_t budget, size_t desired) {
    size_t capacity = 1;
    constexpr size_t maxCapacity = size_t{1} << 31;
    while (capacity < desired && capacity < maxCapacity && capacity <= budget / 2) {
        capacity *= 2;
    }
    if (capacity < 8) {
        throw std::runtime_error("Not enough device memory for explicit buckets");
    }
    return static_cast<unsigned int>(capacity);
}

class ExplicitBuckets {
public:
    ExplicitBuckets(const CSRGraph& graph, int source, Control& status)
        : rVertices_(graph.numNodes) {
        size_t freeBytes = 0;
        size_t totalBytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        // Reserve fixed tables before the timer. Keep part of free memory for
        // the runtime and bound table sizes by the scale of the input graph.
        const size_t budget = freeBytes - freeBytes / 8;
        constexpr size_t bucketBytes = sizeof(Bucket) + sizeof(Ordinal) + sizeof(unsigned int);
        constexpr size_t entryBytes = sizeof(Bucket) + sizeof(int);
        // Parallel edges can create many distinct bucket IDs even when the
        // graph has very few vertices.
        const size_t desired = 2 * (size_t(std::max(graph.numNodes, graph.numEdges)) + 16);
        const unsigned int bucketCapacity = tableCapacity(budget / 8 / bucketBytes,
                                                          desired);
        const unsigned int entryCapacity = tableCapacity(
            (budget - size_t{bucketCapacity} * bucketBytes) / entryBytes, desired);

        bucketIds_.allocate(bucketCapacity);
        bucketSizes_.allocate(bucketCapacity);
        occupiedSlots_.allocate(bucketCapacity);
        entryKeys_.allocate(entryCapacity);
        entryVertices_.allocate(entryCapacity);
        arena_ = {bucketIds_.get(), bucketSizes_.get(), occupiedSlots_.get(),
                  entryKeys_.get(), entryVertices_.get(), bucketCapacity, entryCapacity};

        CUDA_CHECK(cudaMemsetAsync(arena_.bucketIds, 0xFF, size_t{bucketCapacity} * sizeof(Bucket)));
        CUDA_CHECK(cudaMemsetAsync(arena_.bucketSizes, 0, size_t{bucketCapacity} * sizeof(Ordinal)));
        CUDA_CHECK(cudaMemsetAsync(arena_.entryKeys, 0xFF, size_t{entryCapacity} * sizeof(Bucket)));

        const Bucket firstBucket = 0;
        const unsigned int firstSlot = hashSlot(firstBucket, bucketCapacity);
        const Bucket key = entryKey(firstSlot, 0);
        const unsigned int entrySlot = hashSlot(key, entryCapacity);
        CUDA_CHECK(cudaMemcpy(arena_.bucketIds + firstSlot, &firstBucket, sizeof(firstBucket),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena_.occupiedSlots, &firstSlot, sizeof(firstSlot),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena_.entryKeys + entrySlot, &key, sizeof(key),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(arena_.entryVertices + entrySlot, &source, sizeof(source),
                              cudaMemcpyHostToDevice));
        status.currentSlot = firstSlot;
        status.end = 1;
        status.bucketCount = 1;
        status.entryCount = 1;
    }

    bool hasLightWork(const Control& status) const { return begin_ < status.end; }

    void launchLight(DeviceGraph graph, DeviceState state, const Control& status,
                     int numBlocks, int numThreads) {
        relaxLightEdges<<<numBlocks, numThreads>>>(graph, state, arena_, status.currentSlot,
                                                   begin_, status.end, rVertices_.get());
        CUDA_CHECK(cudaGetLastError());
        begin_ = status.end;
    }

    void launchHeavy(DeviceGraph graph, DeviceState state, const Control& status,
                     int numBlocks, int numThreads) const {
        relaxHeavyEdges<<<numBlocks, numThreads>>>(graph, state, arena_, status.currentSlot,
                                                   rVertices_.get(), status.rCount);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemsetAsync(&state.control->rCount, 0, sizeof(unsigned int)));
    }

    void launchFindNext(DeviceGraph, DeviceState state, const Control& status,
                        int numBlocks, int numThreads) {
        findNextBucket<<<numBlocks, numThreads>>>(state, arena_, status.bucketCount);
        CUDA_CHECK(cudaGetLastError());
        selectBucket<<<numBlocks, numThreads>>>(state.control, arena_);
        CUDA_CHECK(cudaGetLastError());
        begin_ = 0;
    }

private:
    DeviceArray<Bucket> bucketIds_;
    DeviceArray<Ordinal> bucketSizes_;
    DeviceArray<unsigned int> occupiedSlots_;
    DeviceArray<Bucket> entryKeys_;
    DeviceArray<int> entryVertices_;
    DeviceArray<int> rVertices_;
    BucketArena arena_{};
    Ordinal begin_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    return delta_stepping::baselineMain<ExplicitBuckets>(argc, argv);
}
