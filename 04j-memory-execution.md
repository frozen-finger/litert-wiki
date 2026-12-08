# Interpreter 内存管理（三）：ArenaPlanner、原地共享与动态执行

[上一篇：Arena 布局](04i-memory-arena.md) · [目录](README.md) · [回到 Invoke](04f-interpreter-invoke.md)

上一节已经能用给定的生命周期计算 offset；现在从 [ArenaPlanner 源码](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/arena_planner.cc)看，生命周期怎么由执行计划算出来，为什么中间张量有时共享同一地址，以及动态输出变化后需要重做哪些工作。

## 1. 从 Subgraph 的分配窗口进入 Planner

```mermaid
flowchart LR
    S["Subgraph"] -->|"持有并调用 1:0..1"| P["ArenaPlanner"]
    P -->|"按执行位置索引 1:N"| NT["nodes_to_tensors_"]
    NT -->|"某位置登记 1:N"| T["该位置开始分配的 Tensor ID"]
    P -->|"记录别名 N:1"| A["实际持有数据的根 Tensor ID"]
    P -->|"调用 1:2"| M["普通 Arena／持久 Arena"]
```

下文的 `node/first_node/last_node` 指执行计划位置，源码通过 `GraphInfo::node(i)` 读取这个位置上的节点。不要拿 Tensor ID 或原始 node ID 代入。

```cpp
ArenaPlanner::ArenaPlanner(TfLiteContext* context,
                           std::unique_ptr<GraphInfo> graph_info,
                           bool preserve_all_tensors, int tensor_alignment,
                           int subgraph_index, TfLiteAllocator* allocator)
    : context_(context),
      graph_info_(std::move(graph_info)),
      arena_(kDefaultArenaAlignment, subgraph_index, allocator),
      has_nonpersistent_memory_(false),
      persistent_arena_(kDefaultArenaAlignment, subgraph_index, allocator),
      preserve_all_tensors_(preserve_all_tensors),
      tensor_alignment_(tensor_alignment),
      last_active_node_(kLastActiveNodeUndefined) {}
```

两个 Arena 的基址都使用 `kDefaultArenaAlignment = 64`；每个张量的偏移对齐由另一个参数 `tensor_alignment_` 决定。构造函数只是建立对象，尚未为具体张量申请 Buffer。

```cpp
TfLiteStatus ArenaPlanner::ResetAllocations() {
  TF_LITE_ENSURE_STATUS(arena_.ClearPlan());
  TF_LITE_ENSURE_STATUS(persistent_arena_.ClearPlan());
  allocs_.clear();
  allocs_.resize(graph_info_->num_tensors());
  last_active_node_ = kLastActiveNodeUndefined;
  return kTfLiteOk;
}
```

全量重置清两个 Arena 的规划、按张量表重建 `allocs_`，并把活动位置设为未定义哨兵；保留底层 Buffer，不保证原数据仍可作为有效张量读出。

```cpp
TfLiteStatus ArenaPlanner::ResetAllocationsAfter(int node) {
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < static_cast<int>(allocs_.size()); ++i) {
    if (allocs_[i].first_node > node && allocs_[i].size > 0) {
      TfLiteTensor& tensor = tensors[i];
      if (tensor.allocation_type == kTfLiteArenaRw) {
        allocs_[i].reset();
        tensor.data.raw = nullptr;
      }
    }
  }
  if (last_active_node_ > node) {
    arena_.CalculateActiveAllocs(allocs_, node);
  } else {
    arena_.PurgeAfter(node);
  }
  last_active_node_ = node;
  return kTfLiteOk;
}
```

后缀重置仅使 `first_node > node`、大小非零且类型为 `kTfLiteArenaRw` 的记录/指针失效。若分配游标曾越过边界，按边界重建活动集；否则从现有集合移除边界之后才开始的项。没有释放两个底层 Buffer，也没有让已执行节点重跑。

## 2. 原地共享：不同于生命周期错开后复用

```cpp
int ArenaPlanner::FindSharedTensor(int tensor_index) {
  auto actual_tensor_it = actual_tensor_id_.find(tensor_index);
  if (actual_tensor_it != actual_tensor_id_.end()) {
    tensor_index = actual_tensor_it->second;
  }
  return tensor_index;
}
```

`actual_tensor_id_` 是一张直接查根表：有表项就返回值，否则返回自己。建表时会对上游输入再查一次根，因此可以把链式别名压到同一个根，并不是每次查询都沿链做递归。

```cpp
bool ArenaPlanner::InputTensorCanBeShared(const TfLiteTensor& input_tensor,
                                          const TfLiteTensor& output_tensor,
                                          int input_id, int output_id,
                                          bool tensor_changed) {
  if (tensor_changed) {
    if (input_tensor.bytes != output_tensor.bytes ||
        input_tensor.bytes <= kScalarTensorBytes) {
      return false;
    }
    if (refcounts_[input_id] > 1) {
      return false;
    }
  }
  for (int input : graph_info_->inputs()) {
    if (input == input_id) {
      return false;
    }
  }
  for (int output : graph_info_->outputs()) {
    if (output == output_id) {
      return false;
    }
  }
  TfLiteAllocationType input_allocation_type = input_tensor.allocation_type;
  TfLiteAllocationType output_allocation_type = output_tensor.allocation_type;
  if (input_allocation_type != output_allocation_type &&
      input_allocation_type != kTfLiteArenaRw) {
    return false;
  }
  if (preserve_all_tensors_) {
    return false;
  }

  return true;
}
```

`InputTensorCanBeShared` 是**早期筛选**，通过不代表 Buffer 已经共享。要分清四层条件：

1. 若内核会修改数据，要求输入输出字节数相同、输入大于 4 字节，且输入引用数不大于 1；对不改数据的候选，这一分支不执行。
2. 不借用图输入作为源，不把图输出作为候选别名；`preserve_all_tensors_` 也会让它直接失败。
3. 这里拒绝的是「两者类型不同，且输入也不是 ArenaRw」，不是无条件要求两者都为 ArenaRw。真正划布局时还会验证根类型和实际字节数，解析地址时再核对是否在同一 Arena。
4. 以上只是在注册允许的前提下筛选，不意味着所有满足形状条件的算子都能原地计算。

```cpp
void ArenaPlanner::IdentifyInPlaceTensors() {
  actual_tensor_id_.clear();
  const int num_execution_nodes = graph_info_->num_execution_nodes();
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < num_execution_nodes; ++i) {
    const TfLiteRegistration& registration = graph_info_->registration(i);
    const TfLiteNode& node = graph_info_->node(i);
    if (node.outputs->size < 1) continue;
    bool tensor_changed =
        !(registration.inplace_operator & kTfLiteInplaceOpDataUnmodified);
    if (registration.inplace_operator == kTfLiteInplaceOpNone) {
      continue;
    }
    int32_t input_id = -1;
    int32_t output_id = node.outputs->data[0];
    const TfLiteTensor& output_tensor = tensors[output_id];
    const int loop_end =
        std::min(kTfLiteMaxSharableOpInputs, node.inputs->size);
    for (int i = 0; i < loop_end; ++i) {
      if (node.inputs->data[i] == kTfLiteOptionalTensor) {
        continue;
      }
      const bool input_shareable =
          registration.inplace_operator & (kTfLiteInplaceOpInput0Shared << i);
      if (input_shareable) {
        const TfLiteTensor& input_tensor = tensors[node.inputs->data[i]];
        if (InputTensorCanBeShared(input_tensor, output_tensor,
                                   node.inputs->data[i], output_id,
                                   tensor_changed)) {
          input_id = node.inputs->data[i];
          break;
        }
      }
    }
    if (input_id == -1) {
      continue;
    }
    int32_t actual_output_tensor_id = FindSharedTensor(input_id);
    if (tensor_changed) {
      if (refcounts_[actual_output_tensor_id] > 1) {
        continue;
      }
    }
    actual_tensor_id_[output_id] = actual_output_tensor_id;
  }
}
```

`inplace_operator` 是注册保存的 64 位位掩码；先从注册判断是否会改写，才有资格检查输入。低位定义见 [common.h](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/c/common.h)：

| 位 | 值 | 含义 |
| --- | --- | --- |
| 0 | 1 | `kTfLiteInplaceOpDataUnmodified`：不修改原数据 |
| 1 | 2 | `kTfLiteInplaceInputCanBeSharedWithCorrespondingOutput`：声明成对输出语义 |
| 2、3、4 | 4、8、16 | `kTfLiteInplaceOpInput{0,1,2}Shared`：相应输入声明可共享 |

接口有「对应输出」标记，但这版 Planner 只检查 `outputs[0]`，最多扫描前三个输入，跳过 Optional，选择第一个合格输入。对于会改写的算子，找到根之后还检查根的引用数；通过才把「输出 ID → 根 ID」放进表。相同的 Buffer 可以同时由多个张量描述引用，但仍只有一个根分配；张量形状、编号与数据地址不必一一对应。

## 3. PlanAllocations：同一张图为何数两种引用

```cpp
TfLiteStatus ArenaPlanner::PlanAllocations() {
  const size_t num_tensors = graph_info_->num_tensors();
  TF_LITE_ENSURE_STATUS(ResetAllocations());
  alloc_node_.assign(num_tensors, kNodeNotAssigned);
  dealloc_node_.assign(num_tensors, kNodeNotAssigned);
  nodes_to_tensors_.clear();
  nodes_to_tensors_.resize(
      std::max(graph_info_->num_execution_nodes(), (size_t)1), {});

  refcounts_.assign(num_tensors, 0);
```

重置分配记录后，`alloc_node_`、`dealloc_node_` 以 Tensor ID 索引；`nodes_to_tensors_` 以执行位置索引，值是该位置需要登记的 Tensor ID 集合；`refcounts_` 是按原 Tensor 统计的引用。没有算子时仍留一个位置给图输入/变量。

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

两个 lambda 分别记录首次分配和结束位置；已记录开始的张量不重复写入，没登记开始（例如模型常量）的张量不登记结束。

```cpp
  for (int tensor_index : graph_info_->outputs()) {
    if (tensor_index != kTfLiteOptionalTensor) {
      ++refcounts_[tensor_index];
    }
  }

  for (int tensor_index : graph_info_->variables()) {
    ++refcounts_[tensor_index];
    TF_LITE_ENSURE(context_, tensor_index != kTfLiteOptionalTensor);
    TF_LITE_ENSURE_STATUS(allocate(0, tensor_index));
    nodes_to_tensors_[0].insert(tensor_index);
  }

  for (int tensor_index : graph_info_->inputs()) {
    if (tensor_index != kTfLiteOptionalTensor) {
      ++refcounts_[tensor_index];
      TF_LITE_ENSURE_STATUS(allocate(0, tensor_index));
      nodes_to_tensors_[0].insert(tensor_index);
    }
  }
```

图输入、输出、变量额外加一以保活；输入和变量进入第 0 位的集合。这里先复制仅带保活基数的本地 `refcounts`，后面两张表各走一条路。

```cpp
  std::vector<int> refcounts = refcounts_;
  const int num_execution_nodes = graph_info_->num_execution_nodes();
  for (size_t i = 0; i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);
    TfLiteIntArray* node_inputs = node.inputs;
    for (int j = 0; j < node_inputs->size; ++j) {
      int tensor_index = node_inputs->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        ++refcounts_[tensor_index];
      }
    }
  }

  IdentifyInPlaceTensors();
```

第一轮：给成员 `refcounts_` 计数，每次只看当时的原始输入编号。用它判断一个可能被改写的输入（含它的根）是否还有多份原始引用，避免误覆盖。

```cpp
  for (size_t i = 0; i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);
    TfLiteIntArray* node_inputs = node.inputs;
    for (int j = 0; j < node_inputs->size; ++j) {
      int tensor_index = node_inputs->data[j];
      if (tensor_index != kTfLiteOptionalTensor) {
        tensor_index = FindSharedTensor(tensor_index);
        ++refcounts[tensor_index];
      }
    }
  }
```

第二轮：本地 `refcounts` 从保活基数开始，节点输入现在按 `FindSharedTensor()` 归并。若两个 Tensor 共用根 Buffer，对其中任何一个的消费，都必须算进根的寿命。

```cpp
  for (size_t i = 0; i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);

    TfLiteIntArray* node_outputs = node.outputs;
    for (int j = 0; j < node_outputs->size; ++j) {
      int tensor_index = node_outputs->data[j];
      if (tensor_index == kTfLiteOptionalTensor) continue;
      nodes_to_tensors_[i].insert(tensor_index);
      TF_LITE_ENSURE_STATUS(allocate(i, tensor_index));
    }

    if (!preserve_all_tensors_) {
      TfLiteIntArray* node_inputs = node.inputs;
      for (int j = 0; j < node_inputs->size; ++j) {
        int tensor_index = node_inputs->data[j];
        if (tensor_index != kTfLiteOptionalTensor) {
          tensor_index = FindSharedTensor(tensor_index);
          --refcounts[tensor_index];
          if (refcounts[tensor_index] == 0) {
            TF_LITE_ENSURE_STATUS(deallocate(i, tensor_index));
          }
        }
      }
    }
  }
  return kTfLiteOk;
}
```

第三轮：登记节点输出及开始位置，再扣除这一步消费的根 Buffer 引用。若归零且不保留全部 Tensor，记录结束位置。**成员 `refcounts_` 判断能不能做别名；本地 `refcounts` 判断已有别名后根何时结束。** 例如 T4、T7 视同一块数据时，后续用 T7 的节点也延长 T4 根的寿命。对未登记结束的结果，哨兵让区间持续；即使某个输出没有后续消费者，这个版本也不会在产生它时主动登记结束。

## 4. ExecuteAllocations：从区间到地址

```cpp
TfLiteStatus ArenaPlanner::ExecuteAllocations(int first_node, int last_node) {
  const size_t num_tensors = graph_info_->num_tensors();
  TF_LITE_ENSURE(context_, num_tensors >= allocs_.size());
  alloc_node_.resize(num_tensors, kNodeNotAssigned);
  dealloc_node_.resize(num_tensors, kNodeNotAssigned);
  allocs_.resize(num_tensors);
  const int num_execution_nodes = graph_info_->num_execution_nodes();
  for (size_t i = first_node;
       i <= static_cast<size_t>(last_node) && i < num_execution_nodes; ++i) {
    const TfLiteNode& node = graph_info_->node(i);
    TfLiteIntArray* node_temporaries = node.temporaries;
    for (int j = 0; j < node_temporaries->size; ++j) {
      int tensor_index = node_temporaries->data[j];
      alloc_node_[tensor_index] = i;
      nodes_to_tensors_[i].insert(tensor_index);
      if (!preserve_all_tensors_) {
        dealloc_node_[tensor_index] = i;
      }
    }
  }
```

先按最新张量表调整容量，为区间内 Prepare 产生的 `temporaries` 登记开始位置；仅在不要求保留全部张量时才把结束也设为当前节点。

```cpp
  std::vector<int32_t> tensors_allocated;
  TF_LITE_ENSURE_STATUS(
      CalculateAllocations(first_node, last_node, &tensors_allocated));
  bool arena_reallocated = false;
  TF_LITE_ENSURE_STATUS(Commit(&arena_reallocated));

  TfLiteTensor* tensors = graph_info_->tensors();
  if (arena_reallocated) {
    for (int i = 0; i < static_cast<int>(num_tensors); ++i) {
      TF_LITE_ENSURE_STATUS(ResolveTensorAllocation(i, tensors));
    }
  } else {
    for (int i = 0; i < static_cast<int>(tensors_allocated.size()); ++i) {
      TF_LITE_ENSURE_STATUS(
          ResolveTensorAllocation(tensors_allocated[i], tensors));
    }
  }

  return kTfLiteOk;
}
```

`CalculateAllocations()` 先给候选算 offset；`Commit()` 再落实容量。如果任一基址变化，就重新解析整个张量表里由此 Planner 负责的地址；否则只解析本轮 `tensors_allocated`。这也是不应跨 Resize/AllocateTensors 持有旧 `data.raw` 的原因。

```cpp
TfLiteStatus ArenaPlanner::ReleaseNonPersistentMemory() {
  TF_LITE_ENSURE_STATUS(arena_.ReleaseBuffer());
  has_nonpersistent_memory_ = false;
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < static_cast<int>(graph_info_->num_tensors()); ++i) {
    TfLiteTensor& tensor = tensors[i];
    if (tensor.allocation_type == kTfLiteArenaRw) {
      tensor.data.raw = nullptr;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus ArenaPlanner::AcquireNonPersistentMemory() {
  bool reallocated;
  TF_LITE_ENSURE_STATUS(arena_.Commit(&reallocated));
  has_nonpersistent_memory_ = true;
  TfLiteTensor* tensors = graph_info_->tensors();
  for (int i = 0; i < static_cast<int>(graph_info_->num_tensors()); ++i) {
    TfLiteTensor& tensor = tensors[i];
    if (tensor.allocation_type == kTfLiteArenaRw) {
      TF_LITE_ENSURE_STATUS(ResolveTensorAllocation(i, tensors));
    }
  }
  return kTfLiteOk;
}

bool ArenaPlanner::HasNonPersistentMemory() {
  return has_nonpersistent_memory_;
}
```

释放只动非持久 Arena，标记不可用并清空普通张量地址；重新获取先按水位 Commit，再逐个恢复这些地址。**恢复的是地址，不是旧内容。** 对外从 Interpreter/Subgraph 的公开释放入口回来，应重新 `AllocateTensors()` 并填输入，再调用 `Invoke()`；Subgraph 的释放入口会置为不可执行状态，不能只看内部的 `HasNonPersistentMemory()`。

```cpp
TfLiteStatus ArenaPlanner::Commit(bool* reallocated) {
  bool arena_reallocated, persistent_arena_reallocated;
  TF_LITE_ENSURE_STATUS(arena_.Commit(&arena_reallocated));
  has_nonpersistent_memory_ = true;
  TF_LITE_ENSURE_STATUS(
      persistent_arena_.Commit(&persistent_arena_reallocated));
  *reallocated = arena_reallocated;
  *reallocated |= persistent_arena_reallocated;
  return kTfLiteOk;
}
```

普通 Arena 提交成功后设置可用状态，再提交持久 Arena。两个基址变化标记按 OR 合并。这里的持久并不意味着变量值永远有效；比如 [全量 AllocateTensors 的收尾](04b-interpreter-prepare.md#32-分配收尾变量最后使用者被替换节点的临时内存)会重置变量。

```cpp
void ArenaPlanner::CreateTensorAllocationVector(
    std::vector<int32_t>* tensors_to_allocate) {
  const TfLiteTensor* tensors = this->graph_info_->tensors();
  auto tensor_compare = [&](int idx1, int idx2) {
    if (alloc_node_[idx1] == 0 && dealloc_node_[idx1] == kNodeNotAssigned) {
      if (alloc_node_[idx2] == 0 && dealloc_node_[idx2] == kNodeNotAssigned) {
        return idx1 < idx2;
      }
      return true;
    }
    if (alloc_node_[idx2] == 0 && dealloc_node_[idx2] == kNodeNotAssigned) {
      return false;
    }

    auto size1 = tensors[idx1].bytes;
    auto size2 = tensors[idx2].bytes;
    if (size1 != size2) {
      return size1 > size2;
    }
    return alloc_node_[idx1] < alloc_node_[idx2];
  };

  std::sort(tensors_to_allocate->begin(), tensors_to_allocate->end(),
            tensor_compare);
}
```

排序分两组：从 0 开始且无已登记结束位置的张量排前面，组内按 Tensor ID；其余按字节数降序，大小相同按**更早的开始位置**排。同大小同开始位置没有额外的 Tensor ID 排序保证。

```cpp
std::vector<int32_t> ArenaPlanner::GetTensorsToAllocate(int first_node,
                                                        int last_node) {
  int num_tensors = static_cast<int>(graph_info_->num_tensors());
  std::vector<int32_t> tensors_to_allocate;
  tensors_to_allocate.reserve(num_tensors);
  for (int i = first_node; i <= last_node; ++i) {
    tensors_to_allocate.insert(tensors_to_allocate.end(),
                               nodes_to_tensors_[i].begin(),
                               nodes_to_tensors_[i].end());
  }
  return tensors_to_allocate;
}
```

遍历的是 `[first_node,last_node]` 中**每个**位置，把该位置登记的张量加入候选，不仅取两个端点。

```cpp
TfLiteStatus ArenaPlanner::CalculateAllocations(
    int first_node, int last_node, std::vector<int32_t>* tensors_allocated) {
  const std::vector<int32_t> tensors_to_allocate =
      GetTensorsToAllocate(first_node, last_node);

  tensors_allocated->reserve(tensors_to_allocate.size());
  TfLiteTensor* tensors = graph_info_->tensors();
  for (const auto& tensor_index : tensors_to_allocate) {
    TfLiteTensor& tensor = tensors[tensor_index];
    if (tensor.allocation_type == kTfLiteArenaRw) {
      if (allocs_[tensor_index].size < tensor.bytes) {
        tensors_allocated->push_back(tensor_index);
      }
    } else if (tensor.allocation_type == kTfLiteArenaRwPersistent) {
      tensors_allocated->push_back(tensor_index);
    }
  }
```

对普通 ArenaRw，只有 `已有记录.size < tensor.bytes` 才加入本轮待布局（等大或变小不因此重新布局）；持久 ArenaRw 会先加入候选，是否申请由后面决定。`tensors_allocated` 是本轮检查和解析的集合，不是「已经完成地址分配」。

```cpp
  if (tensors_allocated->empty()) {
    last_active_node_ = last_node;
    return kTfLiteOk;
  }
  if (first_node < last_active_node_) {
    arena_.ResetAllocs();
    last_active_node_ = first_node;
  } else {
    arena_.PurgeActiveAllocs(first_node);
  }
  CreateTensorAllocationVector(tensors_allocated);
```

空集合只推进活动位置。否则若首位置小于上次结束位置（也覆盖第一次使用未定义哨兵的情况），清普通 Arena 的活动集合；顺序前进则清掉在首位置前就结束的记录。再做上一节的排序。

```cpp
  for (const auto& tensor_index : *tensors_allocated) {
    TfLiteTensor& tensor = tensors[tensor_index];
    auto it = actual_tensor_id_.find(tensor_index);
    if (it != actual_tensor_id_.end()) {
      TfLiteAllocationType allocation_type =
          tensors[it->second].allocation_type;
      if (allocation_type != kTfLiteArenaRw ||
          tensors[it->second].bytes != tensors[it->first].bytes) {
        actual_tensor_id_.erase(it);
      } else {
        continue;
      }
    }
    if (tensor.allocation_type == kTfLiteArenaRw) {
      TF_LITE_ENSURE_STATUS(
          arena_.Allocate(context_, tensor_alignment_, tensor.bytes,
                          tensor_index, alloc_node_[tensor_index],
                          dealloc_node_[tensor_index], &allocs_[tensor_index]));
    }
    if (tensor.allocation_type == kTfLiteArenaRwPersistent &&
        allocs_[tensor_index].size == 0) {
      if (allocs_[tensor_index].size < tensor.bytes) {
        TF_LITE_ENSURE_STATUS(persistent_arena_.Allocate(
            context_, tensor_alignment_, tensor.bytes, tensor_index,
            /*first_node=*/alloc_node_[tensor_index],
            /*last_node=*/std::numeric_limits<int32_t>::max(),
            &allocs_[tensor_index]));
      }
    }
  }
  last_active_node_ = last_node;
  return kTfLiteOk;
}
```

逐个处理候选：

1. 有别名时，若**根**不是 `kTfLiteArenaRw` 或根与别名实际字节数不同，就撤销该映射；否则跳过独立布局。
2. 普通 ArenaRw 调用普通 Arena 的 `Allocate`；持久张量只有当前没有非零记录且确实需要字节时才布局，结束设为 `INT32_MAX`。
3. 撤销别名时不回头重算此前按根归并的生命周期，可能少复用一些空间。最后将 `last_active_node_` 更新到这次区间的末端。

因此「先识别可共享」与「字节已确定后仍可共享」是两次不同的判断。

最后一层同 Arena 检查只放行下面这两种类型配对：

```cpp
bool AreTensorsAllocatedInSameArena(int32_t root_tensor_index,
                                    int32_t tensor_index,
                                    const TfLiteTensor* tensors) {
  if (tensors[root_tensor_index].allocation_type == kTfLiteArenaRw &&
      tensors[tensor_index].allocation_type == kTfLiteArenaRw) {
    return true;
  }
  if (tensors[root_tensor_index].allocation_type == kTfLiteArenaRwPersistent &&
      tensors[tensor_index].allocation_type == kTfLiteArenaRwPersistent) {
    return true;
  }
  return false;
}
```

```cpp
TfLiteStatus ArenaPlanner::ResolveTensorAllocation(int32_t tensor_index,
                                                   TfLiteTensor* tensors) {
  auto actual_tensor_it = actual_tensor_id_.find(tensor_index);
  TfLiteTensor& tensor = tensors[tensor_index];
  int32_t root_tensor_index = actual_tensor_it == actual_tensor_id_.end()
                                  ? tensor_index
                                  : actual_tensor_it->second;
  const TfLiteTensor& root_tensor = tensors[root_tensor_index];
  if (root_tensor_index != tensor_index) {
    if (AreTensorsAllocatedInSameArena(root_tensor_index, tensor_index,
                                       tensors)) {
      ResolveTensorAllocation(root_tensor_index, tensors);
      tensor.data.data = root_tensor.data.data;
      return kTfLiteOk;
    }
  }

  if (tensor.allocation_type == kTfLiteArenaRw) {
    if (allocs_[tensor_index].size != 0) {
      return arena_.ResolveAlloc(context_, allocs_[tensor_index],
                                 &tensor.data.raw);
    }
  }
  if (tensor.allocation_type == kTfLiteArenaRwPersistent) {
    return persistent_arena_.ResolveAlloc(context_, allocs_[tensor_index],
                                          &tensor.data.raw);
  }
  return kTfLiteOk;
}
```

解析时只在根和别名同为普通 ArenaRw、或同为持久 ArenaRw 时才接到同一地址。否则回到各自类型的分配记录。别名与根共享的是数据指针，不是同一个 `TfLiteTensor` 对象。

## 5. 动态输出为什么只重做下游

沿用 [Invoke 篇的 WHERE → CAST](04f-interpreter-invoke.md#4-用-where-看输出怎样在执行时才定形)：输入仍是 `BOOL[2,3]`，但把 `true` 的数量从 3 改为 1，WHERE 的坐标输出就从 `[3,2]` 变为 `[1,2]`。WHERE 的输出是动态张量，不从普通 Arena 取这块数据；读取它的下游节点可能需要新的 Prepare 与普通 Arena 布局。这里讨论的是下游**存在且受影响**的情形，不把仅作为最终输出的动态张量说成一定触发后续执行。

如果位置 `k` 的 `OpInvoke` 改变了动态输出形状，Subgraph 把下次 Prepare 起点设为 `k+1`。之前若已经分配到更远处，就把分配游标拉回，并调用 `ResetAllocationsAfter(k)`；若还没分配到更远处，不需要清一个不存在的后缀。下一轮到达准备点才继续按已知尺寸准备和分配，不从位置 0 重跑整张图。外部显式 `ResizeInputTensor` 再调用 `AllocateTensors` 是另一条链路，不能和 Invoke 内部的动态后缀重做混为一谈。

[Subgraph::InvokeImpl 中的后缀分支](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1836-L1854)：

```cpp
    if (tensor_resized_since_op_invoke_ &&
        HasDynamicTensor(context_, node.outputs, nullptr)) {
      next_execution_plan_index_to_prepare_ = execution_plan_index + 1;

      if (next_execution_plan_index_to_plan_allocation_ >
          next_execution_plan_index_to_prepare_) {
        next_execution_plan_index_to_plan_allocation_ =
            next_execution_plan_index_to_prepare_;
        if (memory_planner_) {
          TF_LITE_ENSURE_STATUS(memory_planner_->ResetAllocationsAfter(
              next_execution_plan_index_to_plan_allocation_ - 1));
        }
      }
    }
```

```mermaid
flowchart LR
    P["PlanAllocations"] -->|"准备可用区间"| E["ExecuteAllocations"]
    E --> C["Calculate offsets → Commit → Resolve"]
    C --> I["Invoke：执行到位置 k"]
    I -->|"动态输出形状变化"| Q{"已分配位置超过 k 吗？"}
    Q -->|"是"| R["ResetAllocationsAfter(k)"]
    Q -->|"否"| H["从 k+1 Prepare 下游"]
    R --> H
    H --> E
```

排查内存或延迟时分开量：首次 `Plan/Allocate`、固定形状的热态 `Invoke`、触发动态 Resize 的 `Invoke`，不要把三者混在同一个平均数。Arena 的容量仅是这个 Planner 的 Buffer 大小，不含模型映射、独立动态堆块、Delegate 资源等；进程 RSS、输入输出字节数、Arena 高水位是不同指标。以上是源码跟读，未据此宣称跑过模型或测得设备上的耗时。
