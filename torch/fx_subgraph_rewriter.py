"""
torch.fx.subgraph_rewriter.replace_pattern 演示

与 fx_transform.py 的手动 node-walking 不同，replace_pattern 是声明式 API:
  - 定义一个 pattern nn.Module（要匹配的子图）
  - 定义一个 replacement nn.Module（替换后的子图）
  - replace_pattern 自动做同构子图匹配 + 替换

核心对比:
  fx_transform.py:  手动遍历 graph.nodes，自己做 if 匹配 + graph.inserting_before + erase_node
  本文件:           写两个 nn.Module，调一个 API，框架自动完成全部工作

演示内容:
  1. SingleBranchModel:  add→relu 出现 1 次 → replace_pattern 替换 1 处
  2. MultiBranchModel:   add→relu 出现 2 次 → replace_pattern 替换 2 处
  3. 用 fx.Interpreter 验证融合后输出一致
"""

import torch
import torch.nn as nn
import operator
import torch.fx as fx
from torch.fx import GraphModule, Interpreter
from torch.fx.subgraph_rewriter import replace_pattern


# ============================================================================
# 1. 自定义融合算子 — 注册为 torch.library 算子
# ============================================================================
@torch.library.custom_op("fxgraph::fused_add_relu", mutates_args=())
def fused_add_relu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """等价于 torch.relu(x + bias) — 单次 kernel 调用"""
    return torch.relu(x + bias)


@fused_add_relu.register_fake
def _(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """abstract shape inference — 返回与 x shape 相同的空张量"""
    return torch.empty_like(x)


# ============================================================================
# 2. Pattern & Replacement 模块 (声明式)
# ============================================================================
class AddReLUPattern(nn.Module):
    """
    这是 pattern —— 描述了我们要"找什么"。
    replace_pattern 会在 target graph 中搜索与此子图同构的结构。

    要匹配的子图:  x ──► add ──► relu ──► out
                    bias ──┘
    """
    def forward(self, x, bias):
        return torch.relu(x + bias)          # add + relu


class FusedAddReLUReplacement(nn.Module):
    """
    这是 replacement —— 描述了"替换成什么"。
    FX tracer 看到 torch.ops.fxgraph.* 自动识别为 leaf call_function，
    不会被 inline 进函数体。

    替换后的子图:  x ──► torch.ops.fxgraph.fused_add_relu ──► out
                    bias ──┘
    """
    def forward(self, x, bias):
        return torch.ops.fxgraph.fused_add_relu(x, bias)


# ============================================================================
# 3. 样例模型
# ============================================================================
class SingleBranchModel(nn.Module):
    """
    forward:  linear → add(bias) → relu → mul(scale) → out
    包含 1 个 add→relu 子图

    算子数: 4 (linear, add, relu, mul)
    融合后: 3 (linear, torch.ops.fxgraph.fused_add_relu, mul)
    """
    def __init__(self, in_features=8, out_features=8):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias   = nn.Parameter(torch.ones(out_features) * 0.1)

    def forward(self, x, scale=2.0):
        a = self.linear(x)
        b = a + self.bias                  # ← add
        c = torch.relu(b)                  # ← relu  } 待融合
        d = c * scale
        return d


class MultiBranchModel(nn.Module):
    """
    forward:  add(bias1) → relu → add(bias2) → relu → out
    包含 2 个 add→relu 子图

    算子数: 4 (add, relu, add, relu)
    融合后: 2 (fused_add_relu, fused_add_relu)
    """
    def __init__(self, dim=8):
        super().__init__()
        self.bias1 = nn.Parameter(torch.ones(dim) * 0.2)
        self.bias2 = nn.Parameter(torch.ones(dim) * 0.5)

    def forward(self, x):
        a = x + self.bias1                 # add  ─┐
        b = torch.relu(a)                  # relu ─┘  第 1 个
        c = b + self.bias2                 # add  ─┐
        d = torch.relu(c)                  # relu ─┘  第 2 个
        return d


# ============================================================================
# 4. 执行后端 — 直接用 fx.Interpreter
# ============================================================================
# torch.library 注册的算子是真正的 torch op，fx.Interpreter.call_function
# 对 call_function(target=torch.ops.xxx) 直接调用 target(*args) 即可正确执行。
# 不再需要自定义 Interpreter 子类 + CUSTOM_OPS 查表。
def eager_run(gm: GraphModule, *inputs) -> torch.Tensor:
    return Interpreter(gm).run(*inputs, enable_io_processing=False)


# ============================================================================
# 5. 主流程
# ============================================================================
def demo_single_branch():
    print("=" * 70)
    print("Demo 1: SingleBranchModel — 1 个 add→relu 模式")
    print("=" * 70)

    torch.manual_seed(42)
    model = SingleBranchModel().eval()
    x = torch.randn(2, 8)
    scale = 2.0

    # Golden reference
    with torch.no_grad():
        ref = model(x, scale)

    # Trace
    gm = fx.symbolic_trace(model)
    print("\n原始 FX Graph:")
    gm.graph.print_tabular()

    pre_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    print(f"算子节点 ({len(pre_ops)}): {[n.name for n in pre_ops]}")

    # ---- 核心 API: replace_pattern ----
    matches = replace_pattern(gm, AddReLUPattern(), FusedAddReLUReplacement())
    print(f"\nreplace_pattern 匹配到 {len(matches)} 处")
    gm.recompile()
    # -----------------------------------

    print("\n融合后 FX Graph:")
    gm.graph.print_tabular()
    post_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    print(f"算子节点 ({len(post_ops)}): {[n.name for n in post_ops]}")

    # 验证
    with torch.no_grad():
        out = eager_run(gm, x, scale)
    print(f"\n原始输出:  {ref[0, :4].tolist()}")
    print(f"融合后输出: {out[0, :4].tolist()}")
    assert torch.allclose(ref, out, atol=1e-6), "输出不一致!"
    print("✓ 输出一致，融合成功")


def demo_multi_branch():
    print("\n\n" + "=" * 70)
    print("Demo 2: MultiBranchModel — 2 个 add→relu 模式")
    print("=" * 70)

    torch.manual_seed(123)
    model = MultiBranchModel().eval()
    x = torch.randn(2, 8)

    with torch.no_grad():
        ref = model(x)

    gm = fx.symbolic_trace(model)
    print("\n原始 FX Graph:")
    gm.graph.print_tabular()

    pre_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    print(f"算子节点 ({len(pre_ops)}): {[n.name for n in pre_ops]}")

    # ---- 同一个 pattern 出现多次 ----
    matches = replace_pattern(gm, AddReLUPattern(), FusedAddReLUReplacement())
    print(f"\nreplace_pattern 匹配到 {len(matches)} 处 (模式重复 {len(matches)} 次)")
    gm.recompile()

    print("\n融合后 FX Graph:")
    gm.graph.print_tabular()
    post_ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_module")]
    print(f"算子节点 ({len(post_ops)}): {[n.name for n in post_ops]}")

    with torch.no_grad():
        out = eager_run(gm, x)
    print(f"\n原始输出:  {ref[0, :4].tolist()}")
    print(f"融合后输出: {out[0, :4].tolist()}")
    assert torch.allclose(ref, out, atol=1e-6), "输出不一致!"
    print("✓ 输出一致，融合成功")


def demo_summary():
    print("\n\n" + "=" * 70)
    print("总结: torch.library 注册 vs @fx.wrap vs 手动改图")
    print("=" * 70)
    print("""
  方式                          │ 自定义算子的性质          │ FX tracer 行为
  ─────────────────────────────┼──────────────────────────┼────────────────────
  @torch.fx.wrap               │ 普通 Python 函数          │ 记录为 leaf node
                               │ 无 autograd / fake 支持  │ 但非标准 torch op
  ─────────────────────────────┼──────────────────────────┼────────────────────
  torch.library.custom_op  ←   │ 真正的 torch 算子          │ 原生识别为 op 调用
  (当前方案)                   │ 有命名空间 torch.ops.xxx   │ 自动 fake / grad 支持
                               │ 可注册 backward / fake    │ Interpreter 无需特殊处理
  ─────────────────────────────┼──────────────────────────┼────────────────────
  手动 node-walking             │ 无自定义算子              │ 对已有节点做图编辑
  (fx_transform.py)            │ 仅做已有 op 的组合替换     │ 不新增算子类型
  """)

    print("所有验证通过。fx.Interpreter 直接执行 torch.ops.fxgraph.fused_add_relu。")
    print(f"torch.library 已注册算子: {torch.ops.fxgraph.fused_add_relu}")


if __name__ == "__main__":
    demo_single_branch()
    demo_multi_branch()
    demo_summary()
