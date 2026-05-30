"""
集合通信测试 —— 使用 Gloo 后端，纯 CPU 执行

功能:
  1. allreduce            — 标准规约广播
  2. allreduce 模拟 reduce_scatter — 用 allreduce + 分片实现 reduce_scatter 语义
  3. 使用 torch.multiprocessing.spawn 启动 4 个进程，模拟 TP4

注意:
  - 纯 CPU 执行，无 CUDA / NCCL
  - 后端强制使用 gloo
  - 每个进程独立检验通信结果

reduce_scatter 语义:
  输入:  每个 rank 持有 shape=(N,) 的张量，所有 rank 先做 element-wise reduce (sum)，
         得到 shape=(N,) 的全局结果，然后按 rank 切分。
  输出:  rank i 得到 global_sum[i*(N//world_size) : (i+1)*(N//world_size)]

用 allreduce 模拟的做法:
  每个 rank 对其全量张量调用 allreduce(sum) → 所有 rank 得到完全相同的全局张量。
  然后每个 rank 按自己的 rank_id 取对应分片，等价于 reduce_scatter 的输出。
"""

import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from typing import Tuple


# ============================================================================
# 工具函数
# ============================================================================
def setup(rank: int, world_size: int):
    """初始化 Gloo 进程组"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
    )


def cleanup():
    """销毁进程组"""
    dist.destroy_process_group()


def print_rank(rank: int, *args, **kwargs):
    """带 rank 前缀的打印"""
    print(f"[rank {rank}]", *args, **kwargs)


# ============================================================================
# 1. allreduce 测试
# ============================================================================
def test_allreduce(rank: int, world_size: int):
    """
    每个 rank 持有一个不同的张量，allreduce(SUM) 后所有 rank 得到相同的累加结果。
    """
    setup(rank, world_size)

    # 每个 rank 创建自己的数据: rank0=[1,2,3,4], rank1=[5,6,7,8], ...
    local = torch.arange(1, 5, dtype=torch.float32) + rank * 4.0
    print_rank(rank, f"allreduce 前 local = {local.tolist()}")

    dist.all_reduce(local, op=dist.ReduceOp.SUM)

    # 预期: 所有 rank 得到 [1+5+9+13, 2+6+10+14, 3+7+11+15, 4+8+12+16] = [28,32,36,40]
    print_rank(rank, f"allreduce 后 local = {local.tolist()}")

    expected = torch.tensor([28.0, 32.0, 36.0, 40.0])
    assert torch.allclose(local, expected), f"allreduce 结果不正确! 期望 {expected}, 得到 {local}"
    print_rank(rank, "✓ allreduce 验证通过")

    cleanup()


# ============================================================================
# 2. 用 allreduce 模拟 reduce_scatter
# ============================================================================
def test_reduce_scatter_via_allreduce(rank: int, world_size: int, N: int = 16):
    """
    用 allreduce + 本地切片模拟 reduce_scatter。

    思路:
      - 每个 rank 持有一个完整的 shape=(N,) 的张量
      - allreduce(SUM) → 所有 rank 得到完全相同的全局张量
      - 每个 rank 取出自己负责的分片 chunk = N // world_size
      - 结果等价于 reduce_scatter(SUM)

    TP4 场景:
      4 个 GPU（这里用进程模拟），每张卡有完整的激活值/梯度，
      需要按列切分到各自负责的分片上继续计算。
    """
    setup(rank, world_size)

    chunk_size = N // world_size
    assert N % world_size == 0, f"N({N}) 必须能被 world_size({world_size}) 整除"

    # 每个 rank 持有一个不同但 shape 相同的全量张量
    local_full = torch.arange(1, N + 1, dtype=torch.float32) * (rank + 1.0)
    print_rank(rank, f"reduce_scatter 前 local_full = {local_full.tolist()}")

    # Step 1: allreduce(SUM) —— 每个 rank 都得到相同的结果
    global_sum = local_full.clone()
    dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)

    # 所有 rank 的 global_sum 现在完全一致
    print_rank(rank, f"allreduce 后 global_sum = {global_sum.tolist()}")

    # Step 2: 每个 rank 取自己的分片
    start = rank * chunk_size
    end = start + chunk_size
    my_chunk = global_sum[start:end].clone()
    print_rank(rank, f"我的分片 [{start}:{end}] = {my_chunk.tolist()}")

    # ---- 验证正确性: 用 Python 直接计算期望值 ----
    # 真实 reduce_scatter(SUM): 所有 rank 的 local_full 求和后，再按 rank 切分
    ref = torch.zeros(N)
    for r in range(world_size):
        ref += torch.arange(1, N + 1, dtype=torch.float32) * (r + 1.0)
    expected_chunk = ref[start:end]
    print_rank(rank, f"期望分片 = {expected_chunk.tolist()}")

    assert torch.allclose(my_chunk, expected_chunk), \
        f"rank {rank}: reduce_scatter 模拟结果不正确!"
    print_rank(rank, "✓ reduce_scatter(SUM) 模拟验证通过")

    cleanup()


# ============================================================================
# 3. 综合测试 —— TP4 场景模拟
# ============================================================================
def test_tp4_scenario(rank: int, world_size: int):
    """
    模拟 TP4 中的一个典型通信模式:

    TP 前向传播中的列并行 Linear:
      - 输入 X shape=(batch, hidden)
      - 权重按列切分为 4 份: W_0, W_1, W_2, W_3
      - 每份权重位于不同的 rank 上
      - 每个 rank 计算自己的 Y_i = X @ W_i，shape=(batch, hidden//4)
      - 需要 allreduce 把各分片拼成完整输出

    但这里用更简化的例子: 模拟梯度规约同步 (gradient sync)
      每个 rank 独立计算了一份梯度，需要通过 allreduce 同步，
      然后各自取负责的权重梯度分片。
    """
    setup(rank, world_size)

    batch, hidden = 2, 8
    chunk = hidden // world_size  # 2

    torch.manual_seed(42 + rank)

    # 模拟每个 rank 上的局部梯度 (全量大小)
    local_grad = torch.randn(batch, hidden)
    print_rank(rank, f"局部梯度:\n{local_grad}")

    # ----- allreduce 同步梯度 -----
    synced_grad = local_grad.clone()
    dist.all_reduce(synced_grad, op=dist.ReduceOp.SUM)
    print_rank(rank, f"同步后梯度 (allreduce SUM):\n{synced_grad}")

    # 验证: 每个 rank 的 synced_grad 应该相同 (跨 rank 广播检查)
    # 由于 Gloo 没有直接的跨 rank 比较，我们用 rank 0 的结果作为基准，通过 broadcast 分发给其他 rank 验证
    if rank == 0:
        baseline = synced_grad.clone()
    else:
        baseline = torch.zeros_like(synced_grad)

    # broadcast rank 0 的结果给所有 rank 作为参考
    dist.broadcast(baseline, src=0)
    assert torch.allclose(synced_grad, baseline), \
        f"rank {rank}: allreduce 后各 rank 梯度不一致!"
    print_rank(rank, "✓ allreduce 同步一致性验证通过")

    # ----- 模拟 reduce_scatter: 每个 rank 取自己负责的分片 -----
    my_slice = synced_grad[:, rank * chunk : (rank + 1) * chunk].clone()
    print_rank(rank, f"我负责的梯度分片 (列 [{rank*chunk}:{(rank+1)*chunk}]):\n{my_slice}")

    # 验证: 拼接所有 rank 的分片应该等于全局 allreduce 结果
    gathered_list = [
        torch.zeros_like(my_slice) for _ in range(world_size)
    ]
    dist.all_gather(gathered_list, my_slice)
    reconstructed = torch.cat(gathered_list, dim=1)
    print_rank(rank, f"从分片重建的全局梯度:\n{reconstructed}")
    assert torch.allclose(reconstructed, baseline), \
        f"rank {rank}: 分片重建后与全局 allreduce 结果不一致!"
    print_rank(rank, "✓ 分片重建验证通过 (等价于 reduce_scatter 正确)")

    cleanup()


# ============================================================================
# 入口: spawn 启动 TP4
# ============================================================================
def run_spawn(fn, world_size: int = 4, name: str = "test"):
    """用 spawn 方式启动多个进程"""
    print(f"\n{'='*65}")
    print(f"启动 {name} (world_size={world_size}, backend=gloo)")
    print(f"{'='*65}")
    mp.spawn(fn, args=(world_size,), nprocs=world_size, join=True)
    print(f"{'='*65}")
    print(f"{name} 全部通过 ✓")
    print()


def main():
    # 确保每次运行端口不被占用（如果之前异常退出）
    print("=" * 65)
    print("集合通信测试套件 —— Gloo 后端 · TP4 · 纯 CPU")
    print("=" * 65)

    # ----- 测试 1: allreduce -----
    run_spawn(test_allreduce, world_size=4, name="test_allreduce")

    # ----- 测试 2: allreduce 模拟 reduce_scatter -----
    run_spawn(test_reduce_scatter_via_allreduce, world_size=4,
              name="test_reduce_scatter_via_allreduce")

    # ----- 测试 3: TP4 综合场景 -----
    run_spawn(test_tp4_scenario, world_size=4, name="test_tp4_scenario")

    print("\n" + "=" * 65)
    print("全部测试通过 ✓")
    print("=" * 65)


if __name__ == "__main__":
    # macOS 下 spawn 模式需要设置启动方法
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # 已经设置过了
    main()
