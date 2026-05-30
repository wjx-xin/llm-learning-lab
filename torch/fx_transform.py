"""
torch.fx 图变换演示：算子融合 (Operator Fusion)

核心流程:
  1. 定义一个包含 add->relu 模式的样例模型
  2. 通过 torch.fx.symbolic_trace 捕获计算图
  3. 手动遍历图节点: 将 add -> relu 融合为一个 torch.ops.fxgraph.fused_add_relu 算子
  4. 将 FX GraphModule 降回 eager 模式执行，验证正确性

与 fx_subgraph_rewriter.py 的对比:
  本文件:  手动 node-walking 实现图改写的完整细节
  fx_subgraph_rewriter.py:  声明式 replace_pattern API

注意:
  - 纯 CPU 执行，无 CUDA
  - 不使用 inductor/TensorRT 等编译后端
  - 底层依然是 eager 逐算子调用，只是图结构被重写了
"""

import torch
import torch.nn as nn
import torch.fx as fx
from torch.fx import GraphModule, Interpreter
import operator


# ============================================================================
# 1. 样例模型 —— 包含几个简单运算，有明确的融合锚点
# ============================================================================
class SampleModel(nn.Module):
    """
    forward 数据流:

      x  ──► linear ──► add(bias) ──► relu ──► mul(scale) ──► out

    其中 add→relu 是一个典型可融合子图 (常见于 Conv+BN+ReLU / Linear+Add+ReLU)
    """
    def __init__(self, in_features: int = 8, out_features: int = 8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias   = nn.Parameter(torch.ones(out_features) * 0.1)

    def forward(self, x: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        a = self.linear(x)           # op: call_module (linear)
        b = a + self.bias            # op: call_function (operator.add)
        c = torch.relu(b)            # op: call_function (torch.relu)
        d = c * scale                # op: call_function (operator.mul)
        return d


# ============================================================================
# 2. 自定义融合算子 —— 注册为 torch.library 算子
# ============================================================================
@torch.library.custom_op("fxgraph::fused_add_relu", mutates_args=())
def fused_add_relu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    融合版算子：等价于 torch.relu(x + bias)
    注册到 torch.ops.fxgraph.fused_add_relu，FX tracer 原生识别为 leaf op，
    不会被 inline；Interpreter 直接调用 __call__ 即可执行。
    """
    return torch.relu(x + bias)


@fused_add_relu.register_fake
def _(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """abstract shape inference"""
    return torch.empty_like(x)


# ============================================================================
# 3. 执行后端 — 直接用 fx.Interpreter
# ============================================================================
# torch.ops.fxgraph.fused_add_relu 是真正的 torch op，
# fx.Interpreter.call_function(target, args) → target(*args) 原生支持。
def eager_run(gm: GraphModule, *inputs) -> torch.Tensor:
    return Interpreter(gm).run(*inputs, enable_io_processing=False)


# ============================================================================
# 4. 手动图变换 Pass —— add→relu 模式匹配与融合
# ============================================================================
def fuse_add_relu_pass(gm: GraphModule) -> GraphModule:
    """
    扫描图中所有 relu 节点：
      如果 relu 的输入来自一个 add（且 add 没有其他使用者），
      则将两个节点替换为一个 torch.ops.fxgraph.fused_add_relu 节点。

    这是"手动改图"的核心教学代码 —— 展示如何直接操作 FX IR。
    """
    graph: fx.Graph = gm.graph
    modified = False

    for node in list(graph.nodes):
        # 找到 call_function target == torch.relu 的节点
        if node.op != "call_function" or node.target != torch.relu:
            continue

        # relu 的输入必须来自另一个节点
        add_node = node.args[0]
        if not isinstance(add_node, fx.Node):
            continue
        # add 在 FX IR 里可能是 operator.add (from x+y) 或 torch.add (from torch.add(x,y))
        if add_node.op != "call_function" or add_node.target not in (operator.add, torch.add):
            continue

        # 确保 add 节点只有 relu 这一个消费者（否则不能安全融合）
        if len(add_node.users) != 1:
            continue

        print(f"  [fuse]  匹配到 add({add_node.name}) -> relu({node.name})，开始融合...")

        # ---- 构造融合节点 ----
        # 用 torch.ops.fxgraph.fused_add_relu 作为 target (真正的 torch op)
        with graph.inserting_before(add_node):
            fused_node = graph.call_function(
                torch.ops.fxgraph.fused_add_relu,
                args=(add_node.args[0], add_node.args[1]),
                kwargs={},
            )
            fused_node.name = f"fused_add_relu_{add_node.name}_{node.name}"

        # 把所有使用 relu 输出的地方重定向到 fused_node
        node.replace_all_uses_with(fused_node)

        # 删除旧的 add 和 relu
        graph.erase_node(node)
        graph.erase_node(add_node)

        modified = True

    if modified:
        graph.lint()          # 检查图结构合法性
        gm.recompile()        # 重新编译 forward，使图修改生效

    return gm


# ============================================================================
# 5. 主流程 —— 演示完整管线
# ============================================================================
def main():
    torch.manual_seed(42)

    device = "cpu"
    model = SampleModel(in_features=8, out_features=8).to(device).eval()
    x = torch.randn(2, 8, device=device)
    scale = 2.0

    # ----- 5a. 原始 eager 输出 (golden reference) -----
    with torch.no_grad():
        ref_out = model(x, scale)

    print("=" * 65)
    print("原始 eager 模型输出:")
    print(ref_out)
    print()

    # ----- 5b. torch.fx trace -----
    gm: GraphModule = fx.symbolic_trace(model)

    print("=" * 65)
    print("Trace 后的 FX Graph (原始):")
    gm.graph.print_tabular()
    print()

    # ----- 5c. 图变换前 eager 执行 (验证 trace 正确) -----
    with torch.no_grad():
        pre_fuse_out = eager_run(gm, x, scale)

    print("=" * 65)
    print("FX Graph 变换前 eager 输出 (应与 ref 一致):")
    print(pre_fuse_out)
    assert torch.allclose(ref_out, pre_fuse_out), "Trace 后输出不一致!"
    print("✓ 与原始 eager 输出一致")
    print()

    # 记录融合前算子数量
    pre_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    pre_count = len(pre_ops)
    print(f"  [融合前] 算子节点列表: {[n.name for n in pre_ops]}")

    # ----- 5d. 执行 add→relu 融合 pass -----
    print()
    print("=" * 65)
    print("执行 add→relu 融合 pass (手动 node-walking)...")
    gm = fuse_add_relu_pass(gm)

    print()
    print("融合后的 FX Graph:")
    gm.graph.print_tabular()
    print()

    # ----- 5e. 图变换后 eager 执行 (验证融合后结果不变) -----
    with torch.no_grad():
        post_fuse_out = eager_run(gm, x, scale)

    print("=" * 65)
    print("FX Graph 融合后 eager 输出 (应与 ref 一致):")
    print(post_fuse_out)
    assert torch.allclose(ref_out, post_fuse_out, atol=1e-6), "融合后输出不一致!"
    print("✓ 与原始 eager 输出一致 —— 融合成功!")
    print()

    # ----- 5f. 总结 -----
    post_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    post_count = len(post_ops)
    print("=" * 65)
    print("总结:")
    print(f"  [融合后] 算子节点列表: {[n.name for n in post_ops]}")
    print(f"  原始图算子数: {pre_count} (linear, add, relu, mul)")
    print(f"  融合后算子数: {post_count} (linear, fused_add_relu, mul)")
    print(f"  自定义算子: {torch.ops.fxgraph.fused_add_relu}")
    print(f"  执行后端: fx.Interpreter (纯 CPU eager)")
    print()


if __name__ == "__main__":
    main()
