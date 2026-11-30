# Interpreter 执行（四）：StableHLO Composite 怎样展开成执行计划

主线：[Prepare 与分配](04b-interpreter-prepare.md#0-从-builder-到-allocatetensors) · 对照：[Delegate 图分区](04e-delegate-partition.md) · [目录](README.md)

在读普通 ADD / ABS 时，节点建好后可以直接准备它的内核。遇到 `STABLEHLO_COMPOSITE` 则多一层：模型允许把一组基础运算作为一个有名字的操作保存；如果当前执行计划还保留这个操作，Runtime 可以用它的分解子图替换这一项。本篇沿用 [Builder 的 Subgraph、节点和索引](03-interpreter-builder.md)，说明**哪些结构被复制、哪些索引还指向外部张量**。

## 1. 模型里的分解，不等于 Delegate 的分区

[StableHLO 的 composite 规范](https://openxla.org/stablehlo/spec#composite)定义了操作与其等价 decomposition 的关系。模型中可以用一个节点表达组合语义，执行时不必早早丢掉这个名字。TFLite FlatBuffer 用 `StableHLOCompositeOptions`保存分解子图索引；[ParseStablehloComposite](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/api/flatbuffer_conversions.cc#L2435-L2469)把它转给运行时 `TfLiteStablehloCompositeParams::subgraph_index`。它不是当前节点所属子图的编号。

```mermaid
flowchart LR
    M["Interpreter 的 Subgraph 表"] -->|"1:N，持有"| G0["主 Subgraph 0"]
    M -->|"同一张表"| G1["分解 Subgraph 1"]
    G0 -->|"1:N，持有节点"| A["CONV_2D → COMPOSITE → SOFTMAX"]
    A -. "COMPOSITE 的 subgraph_index 引用分解图" .-> G1
    G1 -->|"1:N，持有节点"| B["ADD → MUL → RELU"]
    B -. "内联时复制节点并重映射 Tensor" .-> C["主图计划：CONV_2D → ADD → MUL → RELU → SOFTMAX"]
```

多个 Composite 节点可以引用同一分解子图（N:1），每次展开仍要按**当前 Composite 的边界**重新映射（每次 1:N 产生复制节点）。图的所属关系不变：两个 Subgraph 仍各有自己的节点和张量。Delegate 分区则是反方向的改写：选出若干原节点，用后端代理节点表示一个可委托分区。两者可以前后发生，但 `decomposition` 本身不指定 CPU、GPU 或 NPU。

## 2. AllocateTensors 何时展开

[主子图的 AllocateTensors](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L1044-L1062)先调用 `RedoAllDelegates()`，然后才判断：

```cpp
if (options_ && options_->GetShloCompositeInlining() &&
    auto_inline == InliningStrategy::kAutoInline &&
    !IsDelegationSkippable() && !IsFullyDelegated()) {
  TF_LITE_ENSURE_STATUS(InlineCompositeNodes());
}
```

无参重载传入 `kAutoInline`，**不等于选项默认开启**。固定版本 [InterpreterOptions](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/interpreter_options.h#L105-L120)提供开关且[初始为 false](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/interpreter_options.h#L173-L182)。上面的条件也不是「只要曾应用 Delegate 就不能展开」：还要看子图是否可跳过委托，以及当前计划是否全部被委托。

[`InlineCompositeNodes`](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2504-L2549)每轮按**当前执行计划**收集符合过滤条件的 Composite 节点编号，不遍历节点存储里的所有历史项。若有剩余：

1. `UndoAllDelegates()`先复原委托前的执行计划，清理代理节点并把图标回不可执行。没有可恢复的旧计划时直接返回。已被包进代理节点、没有出现在收集结果中的 Composite，不会因此无条件被选中。
2. 用收集到的编号找回节点，读取 `params.subgraph_index`，在该计划位置调用 `ReplaceNodeWithSubgraph`；循环索引改到插入区间末尾。
3. `RedoAllDelegates()`将暂存的已应用 Delegate 逐一重新用于改写后的图，并用新计划重新查找。有嵌套 Composite 时，下一轮可能看到新插入的 Composite。

Undo/Redo 保留的是可重新应用的 Delegate 对象列表；它不是 `ApplyLazyDelegateProviders`重调工厂。真正从列表移除的路径见 [Undo / Redo / Remove](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2273-L2379)和 [Delegate 状态收尾](04e-delegate-partition.md#4-完成改图刷新分配与恢复)。

## 3. ReplaceNodeWithSubgraph：把分解图接到主图

[源码](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/subgraph.cc#L2382-L2502)里的 `subgraph` 局部变量指分解图，而 `this` 是接收展开结果的图。可以把代码分成下面五步。

### 3.1 给分解图的入口和出口对上主图 Tensor

先按槽位把分解图 inputs、outputs 配对到原 Composite 的 inputs、outputs，跳过分解图的 optional 边界。假设主图有 20 个 Tensor，Composite 读 T2/T5/T6、写 T9，分解图输入为 T0/T1/T2、输出为 T5：

| 分解图中的角色 | 分解图 Tensor 编号 | 展开后的引用 |
| --- | --- | --- |
| 三个输入 | T0 / T1 / T2 | 主图 T2 / T5 / T6 |
| 两个局部结果 | T3 / T4 | 主图 T23 / T24 |
| 一个输出 | T5 | 主图 T9 |

这样 `ADD(T0,T1) → T3` 变为 `ADD(T2,T5) → T23`，`MUL(T3,T2) → T4` 变为 `MUL(T23,T6) → T24`，`RELU(T4) → T5` 变为 `RELU(T24) → T9`。后面的 SOFTMAX 仍能沿用本来就消费的 T9。编号只在所属图里有意义；这里特意保留两个图各自的 T5，避免误以为它们天然共享地址。

### 3.2 扩展张量表并取得偏移

```cpp
int tensor_offset = 0;
AddTensors(tensors_count, &tensor_offset);
for (int i = 0; i < tensors_count; ++i) {
  tensors_[tensor_offset + i] = TfLiteTensorClone(subgraph->tensors_[i]);
}
```

`tensor_offset` 等于主图原张量表长度。代码先追加**全部**分解图张量的克隆，再按映射让边界槽位引用原主图 Tensor。不要把「边界上的引用改成 T9」误读成「追加时没拷贝分解图的 T5」。克隆也不等于所有分配类型的数据都深拷贝，[`TfLiteTensorClone`](https://github.com/google-ai-edge/LiteRT/blob/e3c11f0d0e7ec02ecb6fd4ee872d5ee569402f62/tflite/core/c/common.cc#L478-L528)按类型处理数据。

### 3.3 用未委托计划复制节点和内建参数

分解图若保留了委托前的计划，就选它而不是当前代理节点计划。对每个原节点，按 `GetBuiltinDataSize` 得到内建参数块大小；块存在且大小大于 0 时用 `calloc` 另建一份，再 `memcpy` 参数内容。这样两个节点分别维护自己的参数块，但像 `name` 这样从 FlatBuffer 借用的地址仍指向同一批模型字节；因此仍要求原模型的字节有效。这不是「任何带指针的 C++ 对象都能用 memcpy 克隆」。

### 3.4 重映射 inputs、outputs 和 intermediates

```cpp
auto ReMapTensorIndex = [tensor_offset](
    const std::unordered_map<int, int>& map, int tensor_index) {
  if (tensor_index == kTfLiteOptionalTensor) return kTfLiteOptionalTensor;
  auto it = map.find(tensor_index);
  return it != map.end() ? it->second : tensor_index + tensor_offset;
};
```

inputs 用 `input_map`，outputs 用 `output_map`；intermediates 若非 optional，直接加偏移。固定版本明确保留 `kTfLiteOptionalTensor`，不能把 `-1` 加偏移后当成有效 Tensor 编号。多个新节点访问同一个局部结果时，共用的是同一个主图 Tensor 编号，例如 T23。

### 3.5 先落到节点表，再替换执行计划中的一项

```cpp
int cloned_node_index = -1;
TF_LITE_ENSURE_STATUS(AddNodeWithParameters(
    node_inputs, node_outputs, node_intermediates,
    (const char*)decomp_node.custom_initial_data,
    decomp_node.custom_initial_data_size, cloned_node_builtin_data,
    &decom_reg, &cloned_node_index));
execution_plan_.pop_back();
execution_plan_to_insert.push_back(cloned_node_index);
// ...按同样方式复制其余节点，再把整段插到原 Composite 位置。
```

`-1` 是本地输出变量的初始值，不是算子类型；`AddNodeWithParameters` 把新节点编号写回，也把 Registration 值复制进节点表。这个通用接口还会将新编号暂时追加到执行计划尾部，所以此处先 `pop_back`，稍后把一组新编号插回 **Composite 原位置**，只从计划中删掉那一项。最后用 `原位置 + 插入数 - 1` 更新扫描位置（1 个节点替换成 N 个时，最后一个位于当前项之后 N−1 格）。

例如主计划原来是 `[0, 1, 2]`，若新增节点编号为 3、4、5，改为 `[0, 3, 4, 5, 2]`。它不是 `[0, 2, 3, 4, 5]`；SOFTMAX 仍要等 T9 产出。节点表的存储顺序和执行顺序是两套东西。改写完成后回到 [AllocateTensors 的 Prepare 与分配](04b-interpreter-prepare.md#1-prepareopsstartingat逐个执行计划位置准备)，这次看到的是改完图后实际需要准备的计划。
