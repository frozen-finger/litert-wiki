# Interpreter 内存管理（二）：Arena 的布局与底层 Buffer

[上一篇：MemoryPlanner](04h-memory-planner.md) · [目录](README.md) · [下一篇：ArenaPlanner 与动态执行](04j-memory-execution.md)

第一篇的 SimplePlanner 给张量各开一块堆内存。ArenaPlanner 要解决的是另一件事：**用张量的执行区间，一次安排好共享 Buffer 的各段偏移，再把地址写回张量。** 先看它持有什么，随后深入最底层的 Arena。

源码：[ArenaPlanner 声明](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/arena_planner.h) · [Arena 与分配记录](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/simple_memory_arena.h) · [布局与对齐实现](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/simple_memory_arena.cc)。

## 1. ArenaPlanner 持有两种 Arena

```cpp
  ArenaPlanner(TfLiteContext* context, std::unique_ptr<GraphInfo> graph_info,
               bool preserve_all_tensors, int tensor_alignment,
               int subgraph_index = 0, TfLiteAllocator* allocator = nullptr);
```

从构建参数开始：`preserve_all_tensors` 为真时，不在消费结束时结束普通张量的区间，也禁用原地共享；它不能保证 Delegate 的中间值可由 CPU 读。`tensor_alignment` 决定各张量片段的对齐；Arena 基地址对齐是另一层。`subgraph_index` 可用于监控归属；可选的 `TfLiteAllocator` 交给底层 Buffer，未提供或不满足有效性条件时走相应的平台分配路径。

```cpp
  bool InputTensorCanBeShared(const TfLiteTensor& input,
                              const TfLiteTensor& output, int input_id,
                              int output_id, bool tensor_changed);

  void IdentifyInPlaceTensors();

  TfLiteStatus Commit(bool* arena_reallocated);

  void CreateTensorAllocationVector(std::vector<int32_t>* tensors_to_allocate);

  std::vector<int32_t> GetTensorsToAllocate(int first_node, int last_node);

  TfLiteStatus CalculateAllocations(int first_node, int last_node,
                                    std::vector<int32_t>* tensors_allocated);

  TfLiteStatus ResolveTensorAllocation(int32_t tensor_index,
                                       TfLiteTensor* tensors);

  TfLiteStatus CalculateAllocationOfInternalTensors(int node_index);

  TfLiteStatus CalculateDeallocationOfInternalTensors(int node_index);

  int FindSharedTensor(int tensor_index);
```

`InputTensorCanBeShared / IdentifyInPlaceTensors / FindSharedTensor` 负责「谁可以借用谁的地址」；`GetTensorsToAllocate / CreateTensorAllocationVector / CalculateAllocations` 负责候选、排序和布局；`Commit / ResolveTensorAllocation` 最后落实容量及地址。头文件也声明了两个内部张量 helper；这条实际路径把临时张量的起止位置直接登记在 `ExecuteAllocations()`，不要顺着声明误读成额外一层调用。

```cpp

  TfLiteContext* context_;
  std::unique_ptr<GraphInfo> graph_info_;

  std::vector<ArenaAllocWithUsageInterval> allocs_;

  std::vector<std::unordered_set<int32_t>> nodes_to_tensors_;

  std::vector<int32_t> alloc_node_;

  std::vector<int32_t> dealloc_node_;

  SimpleMemoryArena arena_;
  bool has_nonpersistent_memory_;

  SimpleMemoryArena persistent_arena_;

  bool preserve_all_tensors_;

  int tensor_alignment_;

  int last_active_node_;

  std::unordered_map<int32_t, int32_t> actual_tensor_id_;

  std::vector<int> refcounts_;
```

`arena_` 管普通可写张量；`persistent_arena_` 管持久可写张量。两者各管一块底层连续 Buffer，只读模型权重、动态堆块不从这两个 Arena 领取。Planner 的 `allocs_` 按 Tensor ID 持久记录布局，`actual_tensor_id_` 记录共享地址时的「别名 Tensor ID → 根 Tensor ID」，多个别名可以指向同一个根。

```mermaid
flowchart LR
    P["ArenaPlanner"] -->|"持有 1:1；普通"| A["arena_"]
    P -->|"持有 1:1；持久"| B["persistent_arena_"]
    A -->|"持有 1:1"| AB["普通 ResizableAlignedBuffer"]
    B -->|"持有 1:1"| PB["持久 ResizableAlignedBuffer"]
    A -->|"管理 1:N；按 offset 排序"| L["active_allocs_"]
    P -->|"索引 1:N；按 Tensor ID"| R["allocs_"]
    T["普通 TfLiteTensor 的 data.raw"] -.->|"借用 N:1；base + offset"| AB
```

## 2. SimpleMemoryArena：只负责一块 Arena

```cpp
class SimpleMemoryArena {
 public:
  explicit SimpleMemoryArena(size_t arena_alignment, int subgraph_index = 0,
                             TfLiteAllocator* allocator = nullptr)
      : committed_(false),
        high_water_mark_(0),
        underlying_buffer_(arena_alignment, subgraph_index, allocator),
        active_allocs_() {}

  void ResetAllocs();

  void PurgeActiveAllocs(int32_t node);

  void PurgeAfter(int32_t node);

  void CalculateActiveAllocs(
      const std::vector<ArenaAllocWithUsageInterval>& allocs, int32_t node);

  TfLiteStatus Allocate(TfLiteContext* context, size_t alignment, size_t size,
                        int32_t tensor, int32_t first_node, int32_t last_node,
                        ArenaAllocWithUsageInterval* new_alloc);

  TfLiteStatus Commit(bool* arena_reallocated);

  TfLiteStatus ResolveAlloc(TfLiteContext* context,
                            const ArenaAllocWithUsageInterval& alloc,
                            char** output_ptr);

  TfLiteStatus ClearPlan();

  TfLiteStatus ReleaseBuffer();

  size_t GetBufferSize() const { return underlying_buffer_.GetSize(); }

  std::intptr_t BasePointer() const {
    return reinterpret_cast<std::intptr_t>(underlying_buffer_.GetPtr());
  }

  void DumpDebugInfo(const std::string& name,
                     const std::vector<int>& execution_plan) const;

 private:
  bool committed_;
  size_t high_water_mark_;
  ResizableAlignedBuffer underlying_buffer_;
  std::vector<ArenaAllocWithUsageInterval> active_allocs_;
};
```

`SimpleMemoryArena` 同时维护布局账本、底层存储和 `committed_` 状态，但三者不是同一个东西。先看 Buffer 持有的两个地址。

### 2.1 ResizableAlignedBuffer：原地址用于释放，对齐地址用于读写

```cpp
struct PointerAlignedPointerPair {
  char* pointer;
  char* aligned_pointer;
};

class ResizableAlignedBuffer {
 public:
  ResizableAlignedBuffer(size_t alignment, int subgraph_index,
                         TfLiteAllocator* allocator = nullptr)
      : buffer_{nullptr, nullptr},
        data_size_(0),
        alignment_(alignment),
        allocator_(allocator),
        subgraph_index_(subgraph_index) {
    (void)subgraph_index_;
  }

  ~ResizableAlignedBuffer() { Release(); }

  TfLiteStatus Resize(size_t new_size, bool* buffer_reallocated);
  void Release();

  char* GetPtr() const { return buffer_.aligned_pointer; }
  size_t GetSize() const { return data_size_; }
  size_t GetAlignment() const { return alignment_; }

 private:
  ResizableAlignedBuffer(const ResizableAlignedBuffer&) = delete;
  ResizableAlignedBuffer& operator=(const ResizableAlignedBuffer&) = delete;
  ResizableAlignedBuffer(ResizableAlignedBuffer&&) = delete;
  ResizableAlignedBuffer& operator=(ResizableAlignedBuffer&&) = delete;

  PointerAlignedPointerPair buffer_;
  size_t data_size_;
  size_t alignment_;
  TfLiteAllocator* allocator_;

  int subgraph_index_;
};
```

`pointer` 是底层返回的起始地址，负责释放；`aligned_pointer` 是可用于 Tensor 数据的对齐基地址，两者可能相等。`data_size_` 是可用容量，不包含为了对齐额外申请的不可用前缀；`alignment_` 是基地址对齐，`allocator_` 是可选分配器。

### 2.2 ArenaAllocWithUsageInterval：空间和时间是两个坐标

```cpp
struct ArenaAllocWithUsageInterval {
  ArenaAllocWithUsageInterval() { reset(); }

  size_t offset;
  size_t size;
  int32_t tensor;
  int32_t first_node;
  int32_t last_node;

  inline void reset() {
    offset = 0;
    size = 0;
    tensor = -1;
    first_node = -1;
    last_node = -1;
  }

  inline bool operator<(const ArenaAllocWithUsageInterval& other) const {
    return offset < other.offset;
  }
};
```

`offset/size` 描述 Arena 内的字节区间 `[offset, offset+size)`；`first_node/last_node` 描述执行计划位置的闭区间；`tensor` 是张量编号。Planner 的 `allocs_` 按 Tensor ID 查单条分配，Arena 的 `active_allocs_` 按 offset 排序，以便查找缝隙。后者不是完整历史。`high_water_mark_` 是当前规划曾覆盖的最大末端（包含对齐或空洞），不是把所有张量大小相加，也不是整个进程的峰值。移除活动记录不会自动降低它。

## 3. Buffer 怎样增长、对齐与释放

```cpp
TfLiteStatus ResizableAlignedBuffer::Resize(size_t new_size,
                                            bool* buffer_reallocated) {
  if (buffer_reallocated == nullptr || alignment_ == 0) {
    return kTfLiteError;
  }
  *buffer_reallocated = false;
  if (new_size <= data_size_) {
    return kTfLiteOk;
  }
#ifdef TF_LITE_TENSORFLOW_PROFILER
  PauseHeapMonitoring(/*pause=*/true);
#endif
  auto new_buffer =
      AlignedRealloc(buffer_, data_size_, new_size, alignment_, allocator_);
  if (new_size > 0 && new_buffer.pointer == nullptr) {
#ifdef TF_LITE_TENSORFLOW_PROFILER
    PauseHeapMonitoring(/*pause=*/false);
#endif
    return kTfLiteError;
  }
  *buffer_reallocated = (new_buffer.aligned_pointer != buffer_.aligned_pointer);
#ifdef TF_LITE_TENSORFLOW_PROFILER
  OnTfLiteArenaAlloc(subgraph_index_, reinterpret_cast<std::uintptr_t>(this),
                     new_size);
  if (data_size_ > 0) {
    OnTfLiteArenaDealloc(subgraph_index_,
                         reinterpret_cast<std::uintptr_t>(this), data_size_);
  }
  PauseHeapMonitoring(/*pause=*/false);
#endif
  buffer_ = new_buffer;
  data_size_ = new_size;
  return kTfLiteOk;
}
```

`Resize()` 在新容量不大于旧容量时直接返回，因此缩小逻辑字节数不等于归还内存。只有成功增长才替换这组地址；`buffer_reallocated` 看的是对齐基址是否改变，不只看大小有没有变。

```cpp
void ResizableAlignedBuffer::Release() {
  if (buffer_.pointer == nullptr) {
    return;
  }
#ifdef TF_LITE_TENSORFLOW_PROFILER
  OnTfLiteArenaDealloc(subgraph_index_, reinterpret_cast<std::uintptr_t>(this),
                       data_size_);
#endif
  AlignedFree(buffer_, data_size_, alignment_, allocator_);
  buffer_.pointer = nullptr;
  buffer_.aligned_pointer = nullptr;
  data_size_ = 0;
}
```

`AlignedAlloc / AlignedFree / AlignedRealloc` 在 Windows 有单独的实现。以下保留原文追的非 Windows 路径；Windows 默认走 `_aligned_malloc/_aligned_realloc/_aligned_free`，不要将下面的手工对齐过程套到所有平台。

```cpp
tflite::PointerAlignedPointerPair AlignedAlloc(size_t size, size_t alignment,
                                               TfLiteAllocator* allocator) {
  if (alignment == 0) {
    return {nullptr, nullptr};
  }
  if (IsValidTfLiteAllocator(allocator)) {
    char* pointer = reinterpret_cast<char*>(
        allocator->allocate(allocator->data, size, alignment));
    return {pointer, pointer};
  }
```

先检查对齐参数，再尝试有效的自定义分配器；其回调接收所需对齐并直接返回对齐地址。

```cpp
#if TF_LITE_HAS_ALIGNED_ALLOC
  size_t padded_size = 0;
  size_t allocation_size = 0;
  if (!CheckedAdd(size, alignment - 1, &padded_size) ||
      !CheckedAlignTo(alignment, padded_size, &allocation_size)) {
    return {nullptr, nullptr};
  }
  char* pointer =
      reinterpret_cast<char*>(::aligned_alloc(alignment, allocation_size));
  char* aligned_ptr = pointer;
```

若目标支持 `aligned_alloc`，源码先按本版本的 padding 公式求申请大小，检查加法和向上对齐是否溢出，再调用标准接口。申请大小满足对齐倍数约束；不把额外空间记作 Tensor 的有效字节数。

```cpp
#else
  size_t allocation_size = 0;
  if (!CheckedAdd(size, alignment - 1, &allocation_size)) {
    return {nullptr, nullptr};
  }
  char* pointer = reinterpret_cast<char*>(std::malloc(allocation_size));
  char* aligned_ptr = nullptr;
  if (pointer != nullptr) {
    std::uintptr_t aligned_pointer = 0;
    if (!CheckedAlignTo(alignment, reinterpret_cast<std::uintptr_t>(pointer),
                        &aligned_pointer)) {
      std::free(pointer);
      return {nullptr, nullptr};
    }
    aligned_ptr = reinterpret_cast<char*>(aligned_pointer);
  }
#endif
```

否则多申请最多 `alignment-1` 字节，在原始区域内向上对齐。例：16 字节对齐、底层地址为 `0x1003`，对齐基地址为 `0x1010`；仍用 `0x1003` 释放。

```cpp
#if defined(__clang__)
#if __has_feature(memory_sanitizer)
  if (pointer != nullptr) {
    std::memset(pointer, 0, allocation_size);
  }
#endif
#endif
  return {pointer, aligned_ptr};
}
```

Clang 开启 MemorySanitizer 的这条路径会对新块执行 `memset` 清零；不要读成「清零后仍把字节标成未初始化」，也不要认为所有构建均提供初始零数据。

```cpp
void AlignedFree(const tflite::PointerAlignedPointerPair& buffer, size_t size,
                 size_t alignment, TfLiteAllocator* allocator) {
  if (buffer.pointer == nullptr) {
    return;
  }
  if (IsValidTfLiteAllocator(allocator)) {
    allocator->deallocate(allocator->data, buffer.pointer, size, alignment);
    return;
  }
  std::free(buffer.pointer);
}
```

释放传给分配器的是原始指针；如果来自自定义分配器，就回到对应 deallocate，而不是用系统 `free()` 处理。

```cpp
tflite::PointerAlignedPointerPair AlignedRealloc(
    const tflite::PointerAlignedPointerPair& old_buffer, size_t old_size,
    size_t new_size, size_t alignment, TfLiteAllocator* allocator) {
  tflite::PointerAlignedPointerPair new_buffer;
  if (TryCustomAlignedRealloc(old_buffer, old_size, new_size, alignment,
                              allocator, &new_buffer)) {
    return new_buffer;
  }
  new_buffer = AlignedAlloc(new_size, alignment, allocator);
  if (new_size > 0 && new_buffer.pointer == nullptr) {
    return {nullptr, nullptr};
  }
  if (new_size > 0 && old_size > 0) {
    const size_t copy_amount = std::min(new_size, old_size);
    std::memcpy(new_buffer.aligned_pointer, old_buffer.aligned_pointer,
                copy_amount);
  }
  AlignedFree(old_buffer, old_size, alignment, allocator);
  return new_buffer;
}
```

已有旧块且有效分配器提供 `reallocate` 时，优先用其回调；回调被调用后即走其返回结果，不会把失败悄悄当成「没实现」再重试。回调不可用时另开新块，只拷贝两个对齐区间中共同有效的 `min(old_size,new_size)` 字节，最后释放旧块。新申请失败则不释放旧块。

可选回调的判定条件也值得对照：

```cpp
bool TryCustomAlignedRealloc(
    const tflite::PointerAlignedPointerPair& old_buffer, size_t old_size,
    size_t new_size, size_t alignment, TfLiteAllocator* allocator,
    tflite::PointerAlignedPointerPair* new_buffer) {
  if (!IsValidTfLiteAllocator(allocator) || old_buffer.pointer == nullptr ||
      allocator->reallocate == nullptr) {
    return false;
  }
  char* pointer = reinterpret_cast<char*>(allocator->reallocate(
      allocator->data, old_buffer.pointer, old_size, new_size, alignment));
  *new_buffer = {pointer, pointer};
  return true;
}
```

## 4. Allocate：找一段在使用期间无冲突的空间

```cpp
void SimpleMemoryArena::PurgeAfter(int32_t node) {
  for (int i = 0; i < active_allocs_.size(); ++i) {
    if (active_allocs_[i].first_node > node) {
      active_allocs_[i].tensor = -1;
    }
  }
  active_allocs_.erase(
      std::remove_if(active_allocs_.begin(), active_allocs_.end(),
                     [](ArenaAllocWithUsageInterval& alloc) {
                       return alloc.tensor == -1;
                     }),
      active_allocs_.end());
}

void SimpleMemoryArena::PurgeActiveAllocs(int32_t node) {
  for (int i = 0; i < active_allocs_.size(); ++i) {
    if (active_allocs_[i].last_node < node) {
      active_allocs_[i].tensor = -1;
    }
  }
  active_allocs_.erase(
      std::remove_if(active_allocs_.begin(), active_allocs_.end(),
                     [](ArenaAllocWithUsageInterval& alloc) {
                       return alloc.tensor == -1;
                     }),
      active_allocs_.end());
}
```

`PurgeAfter(node)` 去掉**尚未开始**的记录（`first_node > node`）；`PurgeActiveAllocs(node)` 去掉**已经结束**的记录（`last_node < node`）。两者只修剪布局搜索所见的记录，不会逐张量调用 `free()`，也不收缩底层 Buffer。

```cpp
void SimpleMemoryArena::CalculateActiveAllocs(
    const std::vector<ArenaAllocWithUsageInterval>& allocs, int32_t node) {
  active_allocs_.clear();
  for (int i = 0; i < allocs.size(); ++i) {
    if (allocs[i].first_node <= node && allocs[i].last_node >= node) {
      active_allocs_.push_back(allocs[i]);
    }
  }
  std::sort(active_allocs_.begin(), active_allocs_.end());
}
```

`CalculateActiveAllocs()` 从给定记录中重建包含指定节点的活动集，条件是 `first_node <= node && node <= last_node`，之后按 offset 排序。

```cpp
void SimpleMemoryArena::ResetAllocs() { active_allocs_.clear(); }
```

`ResetAllocs()` 只清空活动集合。`ClearPlan()` 才连同水位和提交状态一起重置；稍后会看到两者的区别。

```cpp
TfLiteStatus SimpleMemoryArena::Allocate(
    TfLiteContext* context, size_t alignment, size_t size, int32_t tensor,
    int32_t first_node, int32_t last_node,
    ArenaAllocWithUsageInterval* new_alloc) {
  TF_LITE_ENSURE(context, new_alloc != nullptr);
  TF_LITE_ENSURE(context, alignment != 0);
  TF_LITE_ENSURE(context, alignment <= underlying_buffer_.GetAlignment());
  new_alloc->tensor = tensor;
  new_alloc->first_node = first_node;
  new_alloc->last_node = last_node;
  new_alloc->size = size;
  if (size == 0) {
    new_alloc->offset = 0;
    return kTfLiteOk;
  }
  const size_t kOffsetNotAssigned = std::numeric_limits<size_t>::max();
  size_t best_offset = kOffsetNotAssigned;
  size_t best_offset_fit = kOffsetNotAssigned;

  size_t current_offset = 0;
  for (const auto& alloc : active_allocs_) {
    if (alloc.last_node < first_node || alloc.first_node > last_node) {
      continue;
    }
    size_t aligned_current_offset = 0;
    TF_LITE_ENSURE(context, CheckedAlignTo(alignment, current_offset,
                                           &aligned_current_offset));
    size_t aligned_current_end = 0;
    TF_LITE_ENSURE(context, CheckedAdd(aligned_current_offset, size,
                                       &aligned_current_end));
    if (aligned_current_end <= alloc.offset &&
        alloc.offset - aligned_current_offset < best_offset_fit) {
      best_offset = aligned_current_offset;
      best_offset_fit = alloc.offset - current_offset;
    }
    size_t alloc_end = 0;
    TF_LITE_ENSURE(context, CheckedAdd(alloc.offset, alloc.size, &alloc_end));
    current_offset = std::max(current_offset, alloc_end);
    if (best_offset_fit == 0) {
      break;
    }
  }
  if (best_offset == kOffsetNotAssigned) {
    TF_LITE_ENSURE(context,
                   CheckedAlignTo(alignment, current_offset, &best_offset));
  }

  size_t required_buffer_size = 0;
  TF_LITE_ENSURE(context, CheckedAdd(best_offset, size, &required_buffer_size));
  high_water_mark_ = std::max(high_water_mark_, required_buffer_size);
  new_alloc->offset = best_offset;

  auto insertion_it = std::upper_bound(active_allocs_.begin(),
                                       active_allocs_.end(), *new_alloc);
  active_allocs_.insert(insertion_it, *new_alloc);
  return kTfLiteOk;
}
```

按 offset 扫描旧记录，只把**生命周期有交集**的旧张量当成障碍。步骤如下：

1. `current_offset` 是已扫描障碍覆盖的最远末端；向上对齐为候选起点，再加新张量字节数得到候选末端。
2. 候选末端能放在下一个障碍开始位置之前（可恰好贴边）时，按代码中的 fit 分数保留较好的缝隙。具体比较式使用对齐后的起点，更新式保存 `alloc.offset - current_offset`；不要把它简化成「每次第一处放得下就选」。
3. 没有合适空洞就接在最远末端，按对齐要求向上取整。更新水位，并把新记录按 offset 插回活动表。零字节直接返回 offset 0，不占空间。
 
例如 A 占 `[0,32)`、生命周期 `[0,1]`；B 也需 32 字节，生命周期 `[2,3]`，那么 B 可以复用 offset 0。若 B 从位置 1 开始，A 和 B 在位置 1 仍重叠，普通复用必须另找 offset。这个规则只算**布局**，不会碰实际数据；同一算子允许读写别名是第三篇的另一条机制。

### 4.1 Commit 与 Resolve：容量落实后才有地址

```cpp
TfLiteStatus SimpleMemoryArena::Commit(bool* arena_reallocated) {
  if (arena_reallocated == nullptr) {
    return kTfLiteError;
  }
  committed_ = false;
  TF_LITE_ENSURE_STATUS(
      underlying_buffer_.Resize(high_water_mark_, arena_reallocated));
  committed_ = true;
  return kTfLiteOk;
}
```

`Commit()` 用水位确保 Buffer 容量足够；Resize 成功后才将 `committed_` 置真。基地址可能变化，也可能保持不动。

```cpp
TfLiteStatus SimpleMemoryArena::ResolveAlloc(
    TfLiteContext* context, const ArenaAllocWithUsageInterval& alloc,
    char** output_ptr) {
  TF_LITE_ENSURE(context, committed_);
  TF_LITE_ENSURE(context, output_ptr != nullptr);
  size_t alloc_end = 0;
  TF_LITE_ENSURE(context, CheckedAdd(alloc.offset, alloc.size, &alloc_end));
  TF_LITE_ENSURE(context, underlying_buffer_.GetSize() >= alloc_end);
  if (alloc.size == 0) {
    *output_ptr = nullptr;
  } else {
    *output_ptr = underlying_buffer_.GetPtr() + alloc.offset;
  }
  return kTfLiteOk;
}
```

`ResolveAlloc()` 先检查已提交、输出指针有效、区间末端未溢出且不超过容量，再取 `base + offset`；零字节时给出空指针。 

```cpp
TfLiteStatus SimpleMemoryArena::ClearPlan() {
  committed_ = false;
  high_water_mark_ = 0;
  active_allocs_.clear();
  return kTfLiteOk;
}

TfLiteStatus SimpleMemoryArena::ReleaseBuffer() {
  committed_ = false;
  underlying_buffer_.Release();
  return kTfLiteOk;
}
```

`ClearPlan()` 清水位、活动记录和提交状态，**保留 Buffer**；`ReleaseBuffer()` 释放 Buffer、清提交状态，**保留布局和水位**。这就是为什么同一个 Arena 可以「改规划不立即缩容」，也可以「释放后按原规划重建」，但后者不会还原数据。

回到 [内存管理（三）](04j-memory-execution.md)，看 ArenaPlanner 用执行计划生成这些区间、选择共享地址，并在动态路径中重新建立地址。
