# Interpreter 内存管理（一）：从 Tensor 到 MemoryPlanner

[目录](README.md) · [回到 AllocateTensors](04b-interpreter-prepare.md) · [下一篇：Arena 的布局与 Buffer](04i-memory-arena.md)

在 [Builder 的张量章节](03b-interpreter-tensors.md)里，我们已经从模型读到了张量类型、形状和权重来源。在 [Prepare](04b-interpreter-prepare.md) 里，算子再补齐输出形状和临时张量。现在追一个问题：**谁把这些张量的 `bytes` 和使用时机，变成 CPU 可用的数据地址？**

本文讨论 TFLite 兼容 Interpreter 路径，沿用 Wiki 的 [LiteRT 源码版本](https://github.com/google-ai-edge/LiteRT/tree/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62)。不要把这里的 Arena 当成 LiteRT `CompiledModel`、Delegate 或设备缓冲区的统一分配器。

## 1. 哪些 Tensor 归 Planner 管

| 分配类型 | 数据从哪里来 | 本系列关注点 |
| --- | --- | --- |
| `kTfLiteMmapRo` | 通常引用模型 FlatBuffer 的只读常量；命名不保证文件一定通过 mmap 读取 | Builder 接好引用，不由这里的 Arena 分配 |
| `kTfLiteArenaRw` | 可写运行区：普通输入、输出、中间结果、部分临时张量 | 两种 Planner 都处理；ArenaPlanner 可以在生命周期不交叠时复用 |
| `kTfLiteArenaRwPersistent` | 持久可写区，例如常见的变量张量 | 普通非持久内存释放不清它；不等于永不重置 |
| `kTfLiteDynamic` | 运行时按需分配，例如 WHERE 的动态输出 | 不在这里的 Arena 中；它可能使后续普通张量重新 Prepare 和分配 |
| `kTfLiteCustom`、`kTfLiteNonCpu` 等 | 调用方的自定义内存、Delegate/设备侧内存等 | 不等价于普通 Arena，所有权和可读性按各自接口判断 |

```mermaid
flowchart LR
    I["Interpreter"] -->|"持有 1:N"| S["Subgraph"]
    S -->|"持有 1:N"| T["TfLiteTensor 表"]
    S -->|"按需创建 1:0..1"| P["MemoryPlanner"]
    P -->|"持有 1:1"| G["GraphInfo 视图"]
    G -.->|"借用子图；按执行计划读节点与张量"| S
    P -->|"构建时二选一"| SP["SimplePlanner"]
    P -->|"默认路径"| AP["ArenaPlanner"]
```

## 2. MemoryPlanner：计划、分配、释放是三件事

[MemoryPlanner 接口](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/memory_planner.h)把「执行位置」和「数据地址」分开。`Subgraph::PrepareOpsAndTensors()` 先准备能准备的节点；只在尚无 Planner 时，根据 `TFLITE_USE_SIMPLE_MEMORY_PLANNER` **二选一**创建 Planner，而不是同一个子图同时使用两个。

```cpp
class MemoryPlanner {
 public:
  virtual ~MemoryPlanner() {}

  virtual TfLiteStatus PlanAllocations() = 0;

  virtual TfLiteStatus ExecuteAllocations(int first_node, int last_node) = 0;

  virtual TfLiteStatus ResetAllocations() = 0;

  virtual TfLiteStatus ResetAllocationsAfter(int node) = 0;


  virtual TfLiteStatus ReleaseNonPersistentMemory() = 0;

  virtual TfLiteStatus AcquireNonPersistentMemory() = 0;

  virtual bool HasNonPersistentMemory() = 0;

  virtual void DumpDebugInfo(const std::vector<int>& execution_plan) const = 0;

  virtual void GetAllocInfo(size_t *arena_size,
                            size_t *arena_persist_size) const = 0;
};
```

`PlanAllocations()` 先排定张量的使用区间，不必知道所有具体字节数；`ExecuteAllocations(first, last)` 针对已经 Prepare 的闭区间落实分配。`first/last` 是执行计划位置，不是原始 node ID。重置全部或后缀，处理的是旧规划/分配记录失效，不等价于释放整个 Arena。释放非持久内存则反过来：**释放实际存储、清空数据指针，但保留可重建的规划**；再次获取内存不会恢复旧输入或中间结果。
 
## 3. SimplePlanner：每个张量单独走堆分配

先读 [SimplePlanner](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/simple_planner.cc)，它保留相同的接口，但没有按 offset 拼接的公共 Arena，适合拿来对照。

```cpp
class SimplePlanner : public MemoryPlanner {
 public:
  SimplePlanner(TfLiteContext* context, std::unique_ptr<GraphInfo> graph_info);
```

`context_` 借用子图的 `TfLiteContext`，不接管它的寿命；`graph_info_` 则由 Planner 持有，是读子图 I/O、节点、注册信息和张量表的视图。

```cpp
  void FreeAllAllocations();

  TfLiteStatus ResolveTensorAllocation(int tensor_index);

  TfLiteContext* context_;
  std::unique_ptr<GraphInfo> graph_info_;

  std::vector<SimpleAlloc> allocs_;

  std::vector<int32_t> alloc_node_;

  std::vector<int32_t> dealloc_node_;
```

`alloc_node_` 和 `dealloc_node_` 按 Tensor ID 记录开始与最后使用的位置。`ResolveTensorAllocation()` 不向堆申请内存，只把已记录地址挂回一个 `TfLiteTensor`。实际分配记录存在 `SimpleAlloc` 里：

```cpp
struct SimpleAlloc {
  SimpleAlloc() { reset(); }

  size_t size;
  int32_t node;
  char* ptr;

  inline void reset() {
    size = 0;
    node = 0;
    ptr = nullptr;
  }

  inline bool alloc(size_t new_size, int32_t new_first_node) {
    if (new_size == 0) {
      return false;
    }
    size = new_size;
    node = new_first_node;
    assert(ptr == nullptr);
    ptr = static_cast<char*>(malloc(new_size));
    return true;
  }

  inline void free() {
    if (ptr) {
      ::free(ptr);
    }
    reset();
  }

  void release() {
    if (ptr) {
      ::free(ptr);
      ptr = nullptr;
    }
  }
};
```

`SimpleAlloc` 记字节数、开始位置和堆指针。`free()` 释放堆内存并清零记录；`release()` 只释放堆内存、置空指针，保留 `size/node`，用于稍后按原记录重新获取。

```cpp
void SimplePlanner::FreeAllAllocations() {
  for (SimpleAlloc& alloc : allocs_) {
    alloc.free();
  }
}

TfLiteStatus SimplePlanner::ResetAllocations() {
  FreeAllAllocations();
  allocs_.clear();
  allocs_.resize(graph_info_->num_tensors());
  return kTfLiteOk;
}
```

`ResetAllocations()` 不只释放堆块，还清空并按当前 Tensor 表大小重建 `allocs_`；这和保留大小及节点记录的 `release()` 不同。

```cpp
TfLiteStatus SimplePlanner::ResetAllocationsAfter(int node) {
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < static_cast<int>(allocs_.size()); ++i) {
    if (allocs_[i].node > node && allocs_[i].size > 0) {
      TfLiteTensor& tensor = tensors[i];
      if (tensor.allocation_type == kTfLiteArenaRw) {
        allocs_[i].free();
        tensor.data.raw = nullptr;
      }
    }
  }

  return kTfLiteOk;
}
```

局部重置按「开始位置严格大于 node」筛选已规划的非零 `kTfLiteArenaRw`，释放它们并清空张量指针；跨越边界、已经开始使用的块不在这里释放。注意不是按最后使用位置筛选。

### 3.1 PlanAllocations：先算出生与最后一次使用

```cpp
TfLiteStatus SimplePlanner::PlanAllocations() {
  TF_LITE_ENSURE_STATUS(ResetAllocations());
  alloc_node_.assign(graph_info_->num_tensors(), kNodeNotAssigned);
  dealloc_node_.assign(graph_info_->num_tensors(), kNodeNotAssigned);
```

两张表按 Tensor 数量初始化；`kNodeNotAssigned` 是有符号 `int32_t` 最大值，不是 `uint32_t` 最大值。

```cpp
  std::vector<int> refcounts(graph_info_->num_tensors(), 0);
```

本地引用计数从零开始；后面先把整个子图需要保活的张量加上，再数各节点输入。

```cpp
  auto allocate = [this](int node, int tensor) -> TfLiteStatus {
    if (alloc_node_[tensor] != kNodeNotAssigned) {
      return kTfLiteOk;
    }
    TF_LITE_ENSURE(context_, dealloc_node_[tensor] == kNodeNotAssigned);
    alloc_node_[tensor] = node;
    return kTfLiteOk;
  };

  auto deallocate = [this](int node, int tensor) -> TfLiteStatus {
    if (alloc_node_[tensor] == kNodeNotAssigned) {
      return kTfLiteOk;
    }
    TF_LITE_ENSURE(context_, dealloc_node_[tensor] == kNodeNotAssigned);
    dealloc_node_[tensor] = node;
    return kTfLiteOk;
  };
```

两个 lambda 只更新开始和结束位置，不做堆操作。对未安排开始位置的张量（典型是模型常量），就不记录由 Planner 回收的位置。

```cpp
  for (int tensor_index : graph_info_->outputs()) {
    if (tensor_index != kTfLiteOptionalTensor) {
      ++refcounts[tensor_index];
    }
  }
```

对子图输出加一份额外引用，这份引用不会在扫描节点输入时扣掉，保证结果留给推理调用方读取。

```cpp
  for (int tensor_index : graph_info_->variables()) {
    ++refcounts[tensor_index];
    TF_LITE_ENSURE(context_, tensor_index != kTfLiteOptionalTensor);
    TF_LITE_ENSURE_STATUS(allocate(0, tensor_index));
  }
```

变量也多保留一份引用，开始位置设为 0，和「由哪个节点第一次消费」无关。

```cpp
  for (int tensor_index : graph_info_->inputs()) {
    if (tensor_index != kTfLiteOptionalTensor) {
      ++refcounts[tensor_index];
      TF_LITE_ENSURE_STATUS(allocate(0, tensor_index));
    }
  }
```

子图输入同样额外加一，而不是把最终引用数设成 1。开始位置为 0，调用方可在执行前写入。

```cpp
  const size_t num_execution_nodes = graph_info_->num_execution_nodes();
  for (size_t i = 0; i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);
    TfLiteIntArray* node_inputs = node.inputs;
    for (int j = 0; j < node_inputs->size; ++j) {
      int tensor_index = node_inputs->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        ++refcounts[tensor_index];
      }
    }
  }
```

接着遍历执行计划，每在某节点的输入里出现一次，就加一次；跳过 `kTfLiteOptionalTensor`。

```cpp
  for (size_t i = 0; i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);

    TfLiteIntArray* node_outputs = node.outputs;
    for (int j = 0; j < node_outputs->size; ++j) {
      int tensor_index = node_outputs->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        TF_LITE_ENSURE_STATUS(allocate(i, tensor_index));
      }
    }

    TfLiteIntArray* node_inputs = node.inputs;
    for (int j = 0; j < node_inputs->size; ++j) {
      int tensor_index = node_inputs->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        --refcounts[tensor_index];
        if (refcounts[tensor_index] == 0) {
          TF_LITE_ENSURE_STATUS(deallocate(i, tensor_index));
        }
      }
    }
  }

  return kTfLiteOk;
}
```

最后按执行顺序扫描一遍：先用节点输出登记张量的开始位置，再扣掉该节点消费的每次输入引用。引用降到零时，当前位置就是最后一次消费的位置。例如同一中间张量被位置 1 和 3 的两个节点读取，扫描完位置 1 时不能结束它，直到位置 3 才能记结束。这里算的是 **Tensor 的使用区间**；这份实现的 `ExecuteAllocations()` 仍未按结束位置逐节点释放堆块。

### 3.2 ExecuteAllocations：用 Prepare 给出的字节数分配

```cpp
TfLiteStatus SimplePlanner::ExecuteAllocations(int first_node, int last_node) {
  const size_t num_tensors = graph_info_->num_tensors();
  TF_LITE_ENSURE(context_, num_tensors >= alloc_node_.size());
  alloc_node_.resize(num_tensors, kNodeNotAssigned);
  dealloc_node_.resize(num_tensors, kNodeNotAssigned);
  allocs_.resize(num_tensors);
```

Prepare 可以新增张量，所以按当前 Tensor 表大小扩展三张表；早已登记的项目不必全重建。

```cpp
  const size_t num_execution_nodes = graph_info_->num_execution_nodes();
  for (size_t i = first_node;
       i <= static_cast<size_t>(last_node) && i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);
    TfLiteIntArray* node_temporaries = node.temporaries;
    for (int j = 0; j < node_temporaries->size; ++j) {
      int tensor_index = node_temporaries->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        alloc_node_[tensor_index] = i;
        dealloc_node_[tensor_index] = i;
      }
    }
  }
```

把区间内节点的普通临时张量登记在当前执行位置，开始与结束都等于该位置。

```cpp
  const int total_tensors = static_cast<int>(num_tensors);
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < total_tensors; ++i) {
    if (alloc_node_[i] >= first_node && alloc_node_[i] <= last_node) {
      bool allocated = false;
      TfLiteTensor& tensor = tensors[i];
      if (tensor.allocation_type == kTfLiteArenaRw) {
        if (allocs_[i].size != 0) {
          allocs_[i].free();
          tensor.data.raw = nullptr;
        }
        allocated = allocs_[i].alloc(tensor.bytes, alloc_node_[i]);
      } else if (tensor.allocation_type == kTfLiteArenaRwPersistent) {
        if (allocs_[i].size == 0) {
          allocated = allocs_[i].alloc(tensor.bytes, alloc_node_[i]);
        } else {
          allocated = true;
        }
      }

      if (allocated) {
        TF_LITE_ENSURE_STATUS(ResolveTensorAllocation(i));
      } else if (tensor.allocation_type == kTfLiteArenaRw ||
                 tensor.allocation_type == kTfLiteArenaRwPersistent) {
        tensor.data.raw = nullptr;
      }
    }
  }

  return kTfLiteOk;
}
```

筛选条件是「**开始位置**落在本次区间」，不要求整个生命周期都在区间里。普通可写张量会丢掉旧堆块，按 `tensor.bytes` 申请；持久可写张量只在尚无非零分配记录时申请，否则保留现有块。此处不处理 Arena 类型以外的存储，也不会逐节点执行 `dealloc_node_`；原码保留了相关 TODO 意图：最后使用位置已经算出，实际释放时机还不是这套堆分配循环的一部分。

```cpp
TfLiteStatus SimplePlanner::ResolveTensorAllocation(int tensor_index) {
  TfLiteTensor& tensor = *graph_info_->tensor(tensor_index);
  if (tensor.allocation_type == kTfLiteArenaRw ||
      tensor.allocation_type == kTfLiteArenaRwPersistent) {
    if (allocs_[tensor_index].size != 0) {
      tensor.data.raw = allocs_[tensor_index].ptr;
    } else {
      tensor.data.raw = nullptr;
    }
  }
  return kTfLiteOk;
}
```

非零分配记录取 `allocs_[tensor_index].ptr`，零字节则显式写入 `nullptr`，不是「保持旧指针不变」。张量的指针是借用地址，堆块仍由 SimplePlanner 管理。

```cpp
TfLiteStatus SimplePlanner::ReleaseNonPersistentMemory() {
  const int num_tensors = static_cast<int>(graph_info_->num_tensors());
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < num_tensors; ++i) {
    TfLiteTensor& tensor = tensors[i];
    if (tensor.allocation_type == kTfLiteArenaRw) {
      allocs_[i].release();
      tensor.data.raw = nullptr;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus SimplePlanner::AcquireNonPersistentMemory() {
  const int num_tensors = static_cast<int>(graph_info_->num_tensors());
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < num_tensors; ++i) {
    TfLiteTensor& tensor = tensors[i];
    if (tensor.allocation_type == kTfLiteArenaRw &&
        alloc_node_[i] != kNodeNotAssigned) {
      if (allocs_[i].size != 0 && allocs_[i].ptr == nullptr) {
        allocs_[i].alloc(allocs_[i].size, allocs_[i].node);
      }
      TF_LITE_ENSURE_STATUS(ResolveTensorAllocation(i));
    }
  }
  return kTfLiteOk;
}
```

释放路径清空所有普通 ArenaRw 张量的地址并真正释放各自堆块；获取路径按保留下来的大小和位置按需重新分配，再解析地址。持久堆块不在这条释放路径里。

这里已经看出「张量描述」「规划记录」「数据地址」三者的区别。继续读 [内存管理（二）](04i-memory-arena.md)：默认的 ArenaPlanner 怎样把多个张量放在同一块连续内存上。
