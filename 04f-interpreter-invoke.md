# Interpreter 执行（三）：从 Invoke 到输出可读

上一篇：[执行（二）：Prepare 与分配](04b-interpreter-prepare.md) · [目录](README.md) · 延伸：[Delegate 的图分区](04e-delegate-partition.md)

用 C++ Interpreter 跑一轮时，**先选定输入形状、分配可确定的缓冲区、填入本次输入，再执行计算**。从 Builder 得到的 `inputs()` / `outputs()` 还是同一套 Tensor 编号；区别在于现在要访问的是这个 Tensor 里的实际数据。这里沿用 [Builder（一）](03-interpreter-builder.md#inputs--outputs-是怎样填进去的)的例子：`outputs()[0] == 9` 表示读取第 0 个输出时要找到 T9，不是读取张量表里的 T0。

```mermaid
flowchart TD
    I["Interpreter::Invoke"] --> S["主 Subgraph::InvokeImpl"]
    S --> P["逐个遍历 execution_plan"]
    P -. "每个位置映射到一个节点编号" .-> N["Node + Registration"]
    N --> R["必要时续 Prepare；检查输入可读性"]
    R --> E["OpInvoke：普通内核或 Delegate kernel"]
    E --> D["看动态输出是否改变；评估释放"]
    D -->|还有节点| P
    D -->|子图成功完成| O["默认逐个保证 outputs() 对应 Tensor 可读"]
```

代码对照 LiteRT [`e3c11f0`](https://github.com/google-ai-edge/LiteRT/tree/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62)；片段按阅读目的省略了日志、埋点和重复分支。本篇追的是 TFLite 兼容 API，不把行为直接外推到 [CompiledModel 的 TensorBuffer 路线](05-reading-lab.md#3-路线-b用-compiledmodel-看外部-buffer-怎样绑定)。

## 1. Interpreter 负责一轮调用，Subgraph 负责节点循环

[入口](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/interpreter.cc#L236-L261)和 [状态检查](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1717-L1757)：

1. `Interpreter::Invoke()`只从主子图发起一轮，不主动把 `subgraphs_` 全部依次执行。控制流节点或另一条 API 可进入其他子图，例如 [SignatureRunner](03c-interpreter-nodes.md#3-signaturemetadata-与-delegate-入口)面向签名对应的子图。
2. 启用了取消时，进入新一轮先用 `test_and_set()`把 Interpreter 持有的 atomic flag 设回 true；不会让上一轮的取消直接终止新一轮。**是否启用**看 `cancellation_enabled_`，子图没有接到 flag 时它的指针才为空。
3. `ruy::ScopedSuppressDenormals`用 RAII 临时调整当前线程的浮点环境，在支持的平台减少极小非零浮点数走慢路径的开销，离开作用域恢复。它不是对输入 Tensor 做预处理。
4. `Subgraph::Invoke()`调用 `InvokeImpl()`并上报返回状态。内部拒绝不一致或未准备的图，也拒绝 Planner 存在但非持久内存已经释放的情况。成功分配过与现在仍有可用内存，是两项检查。

```cpp
for (int execution_plan_index = 0;
     execution_plan_index < execution_plan_.size(); execution_plan_index++) {
  if (execution_plan_index == next_execution_plan_index_to_prepare_) {
    TF_LITE_ENSURE_STATUS(PrepareOpsAndTensors());
    TF_LITE_ENSURE(&context_, next_execution_plan_index_to_prepare_ >=
                                  execution_plan_index);
  }
  int node_index = execution_plan_[execution_plan_index];
  TfLiteNode& node = nodes_and_registration_[node_index].first;
  const TfLiteRegistration& registration =
      nodes_and_registration_[node_index].second;
  // ... 输入检查、OpInvoke、动态张量处理。
}
```

如果计划为 `[7, 2, 9]`，上次 AllocateTensors 停在节点 7，Invoke 先跑节点 7，走到**位置 1** 才为节点 2 及可确定的下游续做 Prepare。这个条件接的正是 [上一章的准备游标](04b-interpreter-prepare.md#3-allocatetensors-暂停后invoke-怎样继续)。默认会复用尚有效的计划，不保证每一轮的动态张量大小都一样。

## 2. 进内核前：输入可读、输出缓冲与取消检查

[节点前置检查](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1759-L1834)里有几个容易误读的条件：

```cpp
if (tensor->delegate && tensor->delegate != node.delegate &&
    tensor->data_is_stale) {
  TF_LITE_ENSURE_STATUS(EnsureTensorDataIsReadable(tensor_index));
}
```

- `kTfLiteOptionalTensor`是缺省槽位，循环先跳过。其余输入通过 **节点输入槽位 → Tensor 编号 → 描述及数据**找到，不用再走 Resolver。
- **Delegate 的归属与当前消费者是两件事。** 例如 GPU 生产、CPU 算子消费，内容又标记为 stale，就通过 Delegate 的 `CopyFromBufferHandle`取回；同一个 Delegate 接着用时，这个通用分支不强制回读。不同 Delegate 之间也会触发这个检查。不能把 CPU 发起调用理解成所有 GPU Tensor 都已经回到 CPU。
- 对于 `bytes > 0`、`data.raw == nullptr`且不是 `kTfLiteNonCpu` 的输入，通常报错。窄例外是 RESHAPE 的第二项且不是一维：核对 [RESHAPE 的形状来源](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/kernels/reshape.cc#L98-L111)，可退回内建参数；真正作为形状向量读取的值不能省掉。零字节 Tensor 也不在这个报错条件里。
- [`MayAllocateOpOutput`](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1569-L1583)在启用大张量内存优化时，为缺少地址的动态输出按已有 `bytes`预备缓冲。它不会凭空推导本次输出形状；例如 WHERE 仍要进自己的 Eval。与 [Builder 的大张量选项](03c-interpreter-nodes.md#大张量优化为何在构图末尾再做)对照。
- [取消检查](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1813-L1834)在节点边界：客户端回调 `IsCancelled()`为 true 时返回 `kTfLiteError`；原子 flag 被 `Cancel()`清除时返回 `kTfLiteCancelled`。这段不保证已经在运行的单个内核会立即停下。检查后先预留 Tensor 描述数组容量，再清本节点的 resize 标记并调用回调。节点失败会上报节点信息，取消状态可保留。
- Delegate 声明 `kTfLiteDelegateFlagsPerOperatorProfiling` 时，默认不再记录外层整个代理节点的 operator profile；`ForceDelegateNodeProfiling()`可保留这层。调试不要把外层没有一条记录当成没执行。

## 3. OpInvoke 拿到哪个回调

[OpInvoke](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1491-L1528)和 [OpPrepare](04b-interpreter-prepare.md#2-opprepare-如何找到实际回调)使用同一份已经解析好的 Registration，不会重新 `FindOp`。这里按顺序判断：opaque wrapper 指到旧节点就转调原 registration；真正的外部实现先试 `invoke_with_data`（用外部对象的 `user_data`），再试 opaque `invoke`；否则走普通 `op_reg.invoke`。缺少对应 Invoke 回调报错，和已解析算子允许没有 Prepare 不同。

```cpp
if (op_reg.registration_external) {
  auto* ext = op_reg.registration_external;
  if (ext->node_index != -1) {
    const auto& original = nodes_and_registration_[ext->node_index].second;
    if (original.invoke == nullptr) return kTfLiteError;
    return original.invoke(&context_, node);
  }
  // ... invoke_with_data 优先于 invoke；都不存在则走普通回调。
}
if (op_reg.invoke == nullptr) return kTfLiteError;
return op_reg.invoke(&context_, node);
```

沿用 [ABS 篇的例子](04-resolver-delegate.md#invoke普通量化和-int16-路径)：普通 Registration 的 `invoke`指向 `AbsEval`。内核拿到的是 Subgraph 的 Context；`GetOutputSafe(context, node, slot, &out)`根据节点的槽位找到 `TfLiteTensor*`，**返回的是张量描述**。随后 `GetTensorData<T>(out)`才拿到元素地址，循环把绝对值写进去。Delegate 改图后同一个调用点也可能走 Delegate kernel：先看当前节点及 Registration，再选断点。

## 4. 用 WHERE 看输出怎样在执行时才定形

对照 [WHERE 的 Prepare / Resize](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/kernels/where.cc#L33-L105) 与 [Eval](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/kernels/where.cc#L108-L166)。这里的 WHERE 是**只接受一个 condition 的索引版本**，不是三个输入的 Select。它输出非零元素的坐标，类型是 INT64，形状是 `[非零数, 输入的 rank]`。对常量或持久条件，Prepare 可以先算尺寸；对普通输入，Prepare 只能把输出标成 Dynamic，等本轮值写进去才知道几行。

```cpp
// ResizeOutputTensor<T>：前面已拿到 cond_data、元素总数和 rank。
int true_count = 0;
for (int i = 0; i < size; ++i) {
  if (cond_data[i] != T(0)) ++true_count;
}
TfLiteIntArray* output_dims = TfLiteIntArrayCreate(2);
output_dims->data[0] = true_count;
output_dims->data[1] = cond_rank;
return context->ResizeTensor(context, output_tensor, output_dims);
```

Eval 先对动态输出按 condition 类型调用上面这段，然后才用 `SelectTrueCoords` 写坐标。BOOL 路径为例：`[true, false, true, false]` 得到 shape `[2, 1]`、坐标 `[[0], [2]]`；下一轮输入 shape 仍是 `[4]`，改为 `[false, false, true, false]`，输出变为 `[1, 1]`、`[[2]]`。**输入没有 Resize，并不代表输出形状不变。** 如果需要观察续跑而非只观察输出，在 WHERE 后接一个 [CAST](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/kernels/cast.cc#L567-L602)（INT64 → INT32），让它消费坐标 Tensor，再看 CAST 的 Prepare 何时被调用。

`context->ResizeTensor`会回到 [Subgraph 的桥接函数](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1868-L1914)：维度不变、缓冲存在且字节数符合时能复用；否则进入 `ResizeTensorImpl`。对于此例的动态数值张量，[慢路径](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2150-L2198)会调整它的数据缓冲；这不是让 Planner 在 `AllocateTensors()`时预测输入值。源码里用于下游失效判断的是**维度是否真的改变**，不是只要进入了 `ResizeTensorImpl` 就记一次 resize；例如地址被释放后，原形状的缓冲仍可能要重新分配，而下游尺寸不一定有变化。

以下是无 Delegate、计划 `[7, 2]` 的跟读对照。7 是 WHERE 的节点编号，2 是 CAST 的节点编号：

| 断点 | 先观察什么 |
| --- | --- |
| 第一次 AllocateTensors | WHERE Prepare 把坐标张量标为 Dynamic。记录 `last == 0`，下次 Prepare 从位置 1 开始。 |
| 第一次 Invoke，WHERE Eval | 跟到 `ResizeOutputTensor<bool>` 和 `ResizeTensorImpl`，看到坐标张量成为 `[2,1]`。 |
| 第一次 Invoke，走到位置 1 | 先续跑 `PrepareOpsAndTensors()`，CAST 此时按 `[2,1]` 准备，再执行 CAST。 |
| 第二次 Invoke，只改 condition 的值 | WHERE 输出为 `[1,1]`；上一轮已准备到末尾，游标被推进过，这次先回退到 1 再为 CAST 准备。 |

## 5. 执行收尾：回退准备游标与按需释放

[Invoke 循环尾部](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1828-L1856)只有在本节点执行期间发生 resize **并且**它有 Dynamic 输出时，才把 Prepare 起点设为 `当前位置 + 1`。若内存分配游标已经超前，再把它回退到同一位置，并用 `ResetAllocationsAfter(当前位置)`作废后面的分配。等循环走到下一节点再续跑，只重做相关下游，不从 Builder 重来。

启用张量释放选项时，[MaybeReleaseDynamicTensors](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2820-L2873)检查当前节点的 inputs 和 outputs：

- 只处理 `kTfLiteDynamic`，排除 String、Resource 与**子图**对外 inputs/outputs。这里保护的是子图边界，不是保护当前节点的全部 I/O。
- 用 [分配阶段建立的最后使用映射](04b-interpreter-prepare.md#32-分配收尾变量最后使用者被替换节点的临时内存)比较**节点编号**。例如节点 7 产出 T5，节点 2 最后消费它：节点 7 执行完不释放，节点 2 执行完才可以释放。无人消费且非子图输出时，生产者本身也可能是最后使用者。
- 有数据才释放缓冲，保留 Tensor 槽位和形状描述；下一轮执行仍能按需重建该缓冲。这样释放的是数据，不是改了执行计划。

想看 `ResetAllocationsAfter` 到底删除哪些规划、哪些地址会重新解析，见[内存管理（三）](04j-memory-execution.md#5-动态输出为什么只重做下游)。

## 6. 子图成功不等于输出已可由 CPU 读取

回到 [Interpreter::Invoke 的尾部](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/interpreter.cc#L249-L261)：默认遍历 `outputs()` 里的 **Tensor 编号**。[`EnsureTensorDataIsReadable`](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L929-L941)看到 `data_is_stale == true`才校验 Delegate 和有效的 `buffer_handle`，再通过 `TfLiteDelegateCopyFromBufferHandleInternal`做回读。数据已是最新则不复制；复制失败的状态会返回给调用方，不能只凭子图已执行就读取。

```mermaid
flowchart LR
    O["outputs()：多个输出槽位"] -. "每槽保存一个 Tensor 编号，例如 0 → T9" .-> T["TfLiteTensor"]
    T -. "stale 时经 Delegate 和 buffer_handle 取得数据" .-> B["Delegate 后端缓冲"]
    B -->|"CopyFromBufferHandle"| C["CPU 可读的张量数据"]
```

`SetAllowBufferHandleOutput(true)`跳过的是**这次外层的输出回读**，不跳过上文跨 Delegate/CPU 的中间输入检查，也不保证全图零拷贝。这正是 [代理节点替换](04e-delegate-partition.md#3-创建代理节点并重写执行计划)与缓冲交接的连接点。想在没有 GPU 的环境观察回调，可读 [上游的 opaque delegate 测试](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/delegates/delegate_test.cc#L528-L600)中的 `PrepareCopyFromFree`，跟踪输出 handle、stale 和回读；这是测试入口建议，不意味着测过设备拷贝或时延。
