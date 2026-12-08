# Interpreter 执行（二）：Prepare、内存分配与动态 Invoke

上一篇：[执行（一）](04-resolver-delegate.md) · [目录](README.md) · 下一篇：[执行（三）](04f-interpreter-invoke.md)

普通内核的 Prepare 不等于委托的 Prepare，也不等于已执行节点。先把运行时准备和分配的流程读通，后面就能理解为什么静态 Delegate 应用前还要预跑普通算子的 Prepare。

承接 [ABS 的单节点 Prepare](04-resolver-delegate.md#4-以-abs-跟一次-cpu-算子)：ABS 知道自己的输出怎样跟随输入，但不会安排后续节点。这个工作由 Subgraph 完成。跟读时分清 **算子的 Prepare 回调**、**Subgraph 的准备游标**、**内存规划器的分配游标**；两个游标存的是执行计划位置，不是节点或 Tensor 编号。

想沿这条线读具体实现，可接读[内存管理系列](04h-memory-planner.md)：从 `MemoryPlanner` 接口到 Arena 布局，再到 `Invoke` 中的局部重分配。

## 0. 从 Builder 到 AllocateTensors

[Builder（三）](03c-interpreter-nodes.md)完成后，节点已有 Registration 和张量索引，张量也已有类型、形状等描述，模型只读权重通常已有数据来源；这并不意味着所有运行时张量已有可写地址。C++ 调用顺序通常是「按需 `ResizeInputTensor` → `AllocateTensors` → 取得输入地址并写入 → `Invoke`」。Android Java 的 [`NativeInterpreterWrapper.run`](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/java/src/main/java/org/tensorflow/lite/NativeInterpreterWrapper.java#L239-L281)把尺寸检查、按需分配、写入和执行包在一起，不是跳过分配。动态输出仍可能到 Invoke 才确定。

```mermaid
flowchart TD
    A["Interpreter::AllocateTensors"] --> B["尝试默认 Lazy Delegate"]
    B --> C["主 Subgraph：RedoAllDelegates"]
    C --> D["按条件内联 StableHLO Composite"]
    D --> E{"已经可执行且输入没有 Dynamic？"}
    E -->|是| F["必要时取回非持久内存；校验自定义缓冲区"]
    E -->|否| G["游标归零，重置既有分配"]
    G --> H["PrepareOpsAndTensors：准备可确定的区间并安排地址"]
    H --> I["更新图状态、变量与释放记录"]
```

入口先试 Lazy Delegate，把默认策略留到显式 Delegate 已有机会改图之后。空 provider 列表或主图已完全委托时直接跳过；其他情况下列表被移出，工厂返回空指针则继续下一个。下表区分 [provider 的返回值](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/interpreter.cc#L333-L402)和 [AllocateTensors 的处理](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/interpreter.cc#L190-L198)，两层不是一回事。

| 应用结果 | Lazy Delegate 层 | AllocateTensors 层 |
| --- | --- | --- |
| `kTfLiteOk` | 继续处理 provider | 进入主子图 |
| `kTfLiteError` 或未识别状态 | 以 `kTfLiteError` 退出 | 不进主子图，直接返回错误 |
| `kTfLiteDelegateError` | 结束此轮 provider；改图层尝试撤销已应用委托 | 仍尝试分配 |
| `kTfLiteApplicationError` / `kTfLiteUnresolvedOps` | 直接返回，不会在这里继续尝试下一家 | 仍尝试分配，不代表分配或推理一定成功 |

`kTfLiteUnresolvedOps` 不是「回 CPU 就一定能跑」；如果实际执行计划仍含未解析的 Custom/Flex，后续 Prepare 可能失败。默认工厂是否创建 XNNPACK 还取决于 Resolver 和构建配置，详见 [Delegate（一）](04c-delegate-setup.md#3-显式应用与-lazy-delegate)。

主子图先检查 `consistent_`、恢复临时撤销的 Delegate，再按条件 [展开 Composite](04g-interpreter-composite.md)。然后才到 [是否重新规划的判断](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1044-L1107)：

```cpp
const bool no_reallocations_necessary =
    state_ != kStateUninvokable &&
    !HasDynamicTensorImpl(context_, inputs(), &dynamic_tensor_index_);
```

`kStateUninvokable` 不只表示首次运行；真实改尺寸或改图也可能让图进入这个状态。尤其 [ResizeInputTensor](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1274-L1309)会在尺寸不变、数据地址已存在时短路，只有当委托造成图不可变且确实进入改尺寸路径，才在此处先 Undo。快路径也不是「什么都不做」：之前释放过非持久内存就尝试取回，并且重新校验已登记的自定义分配。慢路径将三个游标归零；已有 Planner 时重置分配，不总是创建新 Planner。下面从单节点的 Prepare 开始看。

## 1. PrepareOpsStartingAt：逐个执行计划位置准备

[固定版本源码：逐节点准备](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1584-L1625)

```text
输入：开始位置 start、要读的计划 plan、用于写回的位置 last
仅当 start == 0：
    扫一遍子图输出，初始化动态标记（包括直接透传的输出）
从 start 开始逐项处理：
    plan[位置] → 节点编号 → (TfLiteNode, TfLiteRegistration)
    为可能新增的 Tensor 槽预留容量
    如启用编译期追踪，记录这次准备事件
    result = 按 registration 调用 OpPrepare
    若 result 既非 OK 也非 OutputShapeNotKnown：
        上报这一节点的失败并结束，不推进 last
    last = 当前计划位置
    若该节点有动态输出，或 result == OutputShapeNotKnown：
        标记子图存在动态张量；以 OK 结束这一轮
走完整个可准备区间后，以 OK 结束
```

1. **先扫边界，再扫节点。** 子图有时原样透传某个输入，没有算子产生该输出，单查节点的 `outputs` 会漏掉它。只有从 0 开始才重新扫描子图边界；从后续位置续跑不重置这段状态。
2. **区分三个编号。** 计划位置用于推进或恢复，节点编号用于找 `nodes_and_registration_`，Tensor 编号用于找张量表。比如计划为 `[7, 2, 9]`，从位置 1 开始准备的是节点 2，写回的进度仍是位置 1，不是节点 2。
3. **扩容不是分配数据。** [EnsureTensorsVectorCapacity](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2561-L2569)在回调之前按「当前大小加预留量」检查容量，需要时按所需容量与扩容比例的较大值 `reserve`，随后刷新 `context_.tensors`。它不增加张量数量、不为推理数据分配 arena，也不保证此前取到的地址不会失效。
4. **何时暂停。** 动态的是节点**输出**才会在这里截断准备；动态临时张量不影响其他节点的输出尺寸，因此不单独构成暂停条件。内核返回 `kTfLiteOutputShapeNotKnown` 即便没有在输出扫描里找到明确的动态 Tensor，也会暂停；不要把它和真正的 Prepare 失败混为一谈。暂停的节点已记为本轮最后准备位置，但并未执行。
5. **记录的对象不同。** `last_execution_plan_index_prepared` 是位置，`dynamic_tensor_index_` 是动态 Tensor 的编号。后者在张量扫描中更新，不能当成恢复游标；仅返回「形状未知」的场合也不一定提供一个新的编号。

对照：[PrepareOpsStartingAt](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1584-L1625)。

```cpp
TfLiteStatus Subgraph::PrepareOpsStartingAt(
    int first_execution_plan_index, const std::vector<int>& execution_plan,
    int* last_execution_plan_index_prepared) {
  if (first_execution_plan_index == 0) {
    has_dynamic_tensors_ =
        HasDynamicTensorImpl(context_, outputs(), &dynamic_tensor_index_);
  }
```

`execution_plan_` 保存节点编号，不是 Tensor 编号。起点是计划位置；只有从位置 0 开始才重新扫子图输出（包括没有生产节点的直通输出），不是把 `dynamic_tensor_index_` 固定设成 0。续跑保留前一段的状态。

```cpp
  for (int execution_plan_index = first_execution_plan_index;
       execution_plan_index < execution_plan.size(); execution_plan_index++) {
    int node_index = execution_plan[execution_plan_index];
    TfLiteNode& node = nodes_and_registration_[node_index].first;
    const TfLiteRegistration& registration =
        nodes_and_registration_[node_index].second;
    EnsureTensorsVectorCapacity();
```

Prepare 之前给描述数组保留空间。若需要 `reserve`，取当前大小加余量与按比例扩容的较大值，并刷新 `context_.tensors`。预留槽容量不等于分配 Tensor 数据。

```cpp
    size_t reserved_capacity = std::max(
        required_capacity, (size_t)(tensors_.capacity() * kTensorCapacityInc));
```

```cpp
#ifdef TF_LITE_TENSORFLOW_PROFILER
    tflite::OnTfLiteOpPrepare(GetTFLiteOpName(registration), subgraph_index_,
                              node_index);
#endif  // TF_LITE_TENSORFLOW_PROFILER
```

只有启用这个编译选项才记录节点准备的 tracing 事件；它不改变 Prepare 的分支含义。

```cpp
    const TfLiteStatus op_prepare_status = OpPrepare(registration, &node);
    if (op_prepare_status != kTfLiteOk &&
        op_prepare_status != kTfLiteOutputShapeNotKnown) {
      ReportOpError(&context_, node, registration, node_index,
                    "failed to prepare");
      return op_prepare_status;
    }

    *last_execution_plan_index_prepared = execution_plan_index;

    if (HasDynamicTensor(context_, node.outputs, &dynamic_tensor_index_) ||
        op_prepare_status == kTfLiteOutputShapeNotKnown) {
      has_dynamic_tensors_ = true;
      return kTfLiteOk;
    }
  }
  return kTfLiteOk;
}
```

**为什么会停在动态节点，而不是等它的下游先 Prepare？** 下游可能要用它的实际输出尺寸来决定缓冲区大小。假设计划是 `[7, 2, 9]`，节点 7 产出动态 Tensor：本轮可记下位置 0 并暂时结束；这不表示节点 7 已经 Invoke，也不表示 Tensor 编号是 0。普通的动态临时 Tensor 不触发这个停止规则。

## 2. OpPrepare 如何找到实际回调

[Resolver 篇](04-resolver-delegate.md#1-resolver-查找什么)已经查到 Registration，这一步只决定调用它的哪个回调，不再查 `FindOp()`。可以先跟普通内核的 `op_reg.prepare`，再回来看 opaque 包装和转发分支。

[固定版本源码：普通与不透明回调](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1419-L1491)

| 按顺序判断的情形 | 实际路径 |
| --- | --- |
| 有 `registration_external`，且 wrapper 记录了原节点编号 | 通过节点编号取原 `TfLiteRegistration`，调用原实现的 Prepare。 |
| 外部对象提供 `prepare_with_data` | 使用外部对象自己的 `user_data`；传入不透明 Context 和 Node。它不是 `TfLiteNode::user_data`。 |
| 外部对象只提供 `prepare` | 调用无 data 参数的不透明回调。 |
| 以上都未接管 | 回到普通 `registration.prepare`。 |
| 最终没有回调 | 已解析的算子可以成功跳过；未解析的 Custom/Flex 占位项返回 `kTfLiteUnresolvedOps`。 |

原笔记里「外部包装可以复用原生算子」的关键是第一行：有不透明对象不代表重写了一遍 ABS，也不代表每次都通过 ext 对象自身的回调。排查先看是不是 wrapper，再查两个回调和 user data 来源。

对照：[OpPrepare](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1419-L1491)。

<details>
<summary>展开这段 C++ 跟读代码</summary>

```cpp
TfLiteStatus Subgraph::OpPrepare(const TfLiteRegistration& op_reg,
                                 TfLiteNode* node) {
  if (op_reg.registration_external) {
    if (op_reg.registration_external->node_index != -1) {
      TfLiteRegistration* referenced_registration =
          &nodes_and_registration_[op_reg.registration_external->node_index]
               .second;
      if (referenced_registration->prepare == nullptr) {
        if (IsUnresolvedCustomOp(op_reg)) {
          ReportError(
              "Encountered unresolved custom op: %s.\nSee instructions: "
              "https://www.tensorflow.org/lite/guide/ops_custom ",
              op_reg.custom_name ? op_reg.custom_name : "UnknownOp");
          return kTfLiteUnresolvedOps;
        } else {
          return kTfLiteOk;
        }
      }
      return referenced_registration->prepare(&context_, node);
    }
    if (op_reg.registration_external->prepare_with_data) {
      void* user_data = op_reg.registration_external->user_data;
      return op_reg.registration_external->prepare_with_data(
          user_data, reinterpret_cast<TfLiteOpaqueContext*>(&context_),
          reinterpret_cast<TfLiteOpaqueNode*>(node));
    }
    if (op_reg.registration_external->prepare) {
      return op_reg.registration_external->prepare(
          reinterpret_cast<TfLiteOpaqueContext*>(&context_),
          reinterpret_cast<TfLiteOpaqueNode*>(node));
    }
  }
```

</details>

`registration_external` 连接不透明算子 API。先看是否有回指原节点的 wrapper，再判断外部对象是否实现带 data 或不带 data 的回调；此处的外部 user data 不等于 `node.user_data`。

- 第一种情况下，external是内部registration算子的包装，例如使用operator对已有的算子abs做一层封装后可以作为ABI稳定的接口暴露
- 第二种情况代表外部算子使用TfLiteOperatorSetPrepareWithData注册的operator，通过这个方法注册的operator可以通过不同的userdata决定不同的自定义配置和状态
- 第三种情况代表使用TfLiteOperatorSetPrepare注册回调

```cpp
  if (op_reg.prepare == nullptr) {
    if (IsUnresolvedCustomOp(op_reg)) {
      if (IsFlexOp(op_reg.custom_name)) {
        ReportError(
            "Select TensorFlow op(s), included in the given model, is(are) not "
            "supported by this interpreter. Make sure you apply/link the Flex "
            "delegate before inference. For the Android, it can be resolved by "
            "adding \"org.tensorflow:tensorflow-lite-select-tf-ops\" "
            "dependency. See instructions: "
            "https://www.tensorflow.org/lite/guide/ops_select");
      } else {
        ReportError(
            "Encountered unresolved custom op: %s.\nSee instructions: "
            "https://www.tensorflow.org/lite/guide/ops_custom ",
            op_reg.custom_name ? op_reg.custom_name : "UnknownOp");
      }
      return kTfLiteUnresolvedOps;
    }
    return kTfLiteOk;
  }
  return op_reg.prepare(&context_, node);
}
```

已解析算子可以没有 Prepare，实现返回成功；没有解析到实现的 Custom/Flex 才在这里报告 unresolved。回到循环时，`kTfLiteOutputShapeNotKnown` 与真正失败一样需要区分处理：它使本轮准备暂停，但可成功返回给调用方。

## 3. AllocateTensors 暂停后，Invoke 怎样继续

[准备与内存规划](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1627-L1700) · [Invoke 续跑](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1743-L1757) · [动态输出重置](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1828-L1856)

- **准备原计划与当前计划。** 若有已应用的委托要求先传播形状，并且保存了委托前的计划，例程先用原计划准备，再准备实际执行的计划。不要只根据字段名猜传参：该快照原计划分支写回 `next_original_execution_plan_index_to_prepare_`，实际传给调用的起点却是 `next_execution_plan_index_to_prepare_`。
- **已经准备到哪里，只分配到哪里。** 当前计划的 Prepare 游标更新为 `last + 1`。需要时建立内存规划器并规划，再对本轮已准备区间执行分配；核对自定义分配后推进分配游标。Prepare 与分配是两步，不是 `OpPrepare` 调完就等于所有数据已分配。
- **执行时继续。** 例如节点 7 的输出大小由输入内容决定，后续节点 2 依赖它。初始准备可先停在节点 7；Invoke 执行节点 7 后，走到计划位置 1 才继续准备节点 2。如果本轮执行让动态输出改变大小，准备起点重设为当前项之后；已超前规划的下游内存也会被重置。不会从计划位置 0 无条件重做整图。

把上一节的计划 `[7, 2, 9]` 走完：若节点 7 的输出大小取决于输入值，`AllocateTensors()` 可以先准备位置 0，把下次 Prepare 的起点记成 1，并执行本段可做的分配。填入数据、调用 `Invoke()` 后，节点 7 先产生实际输出；走到位置 1 才继续准备依赖它的节点 2。若之后运行时输出再次变大或变小，回退的是受影响的下游准备和分配进度，不是重做整个 Builder。

对照：[准备和分配](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1627-L1700) · [执行中续跑](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1743-L1757) · [动态输出改变时回退](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1828-L1856)。

这个循环在 [静态 Delegate 的改图预检查](04c-delegate-setup.md#静态委托为何先跑普通算子的-prepare)还会出现一次。那时跑普通内核的 Prepare，是为了先判断图能否满足 Delegate 的形状要求；随后才会进入 Delegate 自己的 Prepare。

### 3.1 两份计划、两种 Planner 和自定义分配

先厘清上一篇 [ABS 的 ResizeTensor](04-resolver-delegate.md#resizetensor-的快慢路径)与这一层的分工：内核告诉 Runtime 输出需要多大；Planner 决定适用的张量数据放在哪。对于已经有文件只读地址或调用方自带地址的张量，并不是在这里再 malloc 一份。以下按 [PrepareOpsAndTensors](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1627-L1701) 摘出骨架：

```cpp
if (prepare_original_plan) {
  // 只有保存过原计划，且至少一个活跃 Delegate 要求传播形状。
  int last_original = 0;
  TF_LITE_ENSURE_STATUS(PrepareOpsStartingAt(
      next_execution_plan_index_to_prepare_, pre_delegation_execution_plan_,
      &last_original));
  next_original_execution_plan_index_to_prepare_ = last_original + 1;
}
// ... Prepare 当前 execution_plan_，推进 Prepare 游标。
if (!memory_planner_) {
#ifdef TFLITE_USE_SIMPLE_MEMORY_PLANNER
  memory_planner_.reset(new SimplePlanner(&context_, CreateGraphInfo()));
#else
  memory_planner_ = std::make_unique<ArenaPlanner>(
      &context_, CreateGraphInfo(), ShouldPreserveAllTensors(),
      kDefaultTensorAlignment, subgraph_index_, allocator_);
#endif
  memory_planner_->PlanAllocations();
}
TF_LITE_ENSURE_STATUS(memory_planner_->ExecuteAllocations(
    next_execution_plan_index_to_plan_allocation_, last_exec_plan_index_prepared));
// ... 验证外部分配后再推进分配游标。
```

- **原计划先传播形状，当前计划才实际执行。** `kTfLiteDelegateFlagsRequirePropagatedShapes` 的意思是让原有内核提供形状推导。这里是在改图后为本轮准备，不等于 [静态 Delegate 改图前的预检查](04c-delegate-setup.md#静态委托为何先跑普通算子的-prepare)。固定版本实际使用哪个起点见上面代码，不凭字段名推断。
- **Plan 不等于 Execute。** [SimplePlanner](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/simple_planner.cc)按张量分别管理适用的 CPU 分配；[ArenaPlanner](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/arena_planner.cc)结合生命周期、大小、对齐和保留策略，为可复用的张量安排共享池偏移。`PlanAllocations()`分析计划上的使用关系；`ExecuteAllocations(first, last)`按当前已知的字节数处理本轮范围，落实可用地址。动态张量仍有自己的分配路径。
- **外部内存是借用，不是接管。** [SetCustomAllocationForTensor](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2715-L2741)把调用方的 `{data, bytes}` 以 Tensor 编号记入 map；检查分配类型、空指针和对齐（除非设置跳过对齐检查的标志）。大小推迟到形状传播后核对，要求可用字节数不少于 Tensor 所需字节数；调用方要保证地址在使用期间有效。位置从 0 开始时还核对子图输入，跳过 optional slot。注意固定版本的输出检查循环直接用 `nodes_and_registration_[node_idx]`，没有再查 `execution_plan_[node_idx]`；跟读时不要把这段写成「必然按重排后的节点顺序验证」。

### 3.2 分配收尾：变量、最后使用者、被替换节点的临时内存

[AllocateTensors 慢路径的收尾](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1099-L1157)把状态置为可执行，然后做三件事。这时仍没写入本轮输入，也没执行节点：

1. **变量张量。** `ResetVariableTensors()`只遍历 `is_variable` 张量；持久 arena 变量用 `ResetVariableTensor` 初始化，INT8 使用量化零点，其他路径通常填零；自定义存储留给调用方，不在这里重置。连续 Invoke 可继续使用变量状态，不要拿反复调用 AllocateTensors 代替显式重置。
2. **动态张量最后使用者。** [InitializeTensorReleaseMap](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2798-L2818)按执行顺序遍历每个节点的 inputs 和 outputs，同一张量多次出现时后写覆盖先写。值存的是最后处理它的**节点编号**，不是它在计划中的位置。写入输出也重要：有的中间结果只有生产者，没有消费者。与 [Invoke 后释放](04f-interpreter-invoke.md#5-执行收尾回退准备游标与按需释放)配合看。
3. **委托替换后不再执行的临时张量。** 用原计划节点集合减当前计划节点集合，对剩余节点的 temporaries 调用 `TfLiteTensorDataFreeWithAllocator`，并把 `bytes` 设为 0。这个清理只针对被移出执行计划的原节点临时区，不等于释放整池或所有中间张量。

| [TfLiteTensorDataFreeWithAllocator](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/c/common.cc#L351-L379) 接到的类型 | 这一步做什么 |
| --- | --- |
| `kTfLiteDynamic` / `kTfLitePersistentRo` | 地址非空时走 allocator 释放路径，未提供分配器时使用默认释放。 |
| `kTfLiteVariantObject` | 对非空 VariantData 对象执行 `delete`。 |
| Arena、Custom、MmapRo 等 | 不直接释放其底层 pool、外部内存或模型映射。 |

这些分支最后都会将该非空 Tensor 对象的 `data.raw` 清空；**指针清空与底层存储释放不是一件事**。下一篇顺着 [Invoke 的节点循环与输出回读](04f-interpreter-invoke.md)走。
