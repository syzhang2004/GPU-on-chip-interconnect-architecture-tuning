# H100 真机 vs FlashGPU-Sim：L2 与 NoC 实测带宽对比套件

用于在同一套 CUDA 算子下，分别测量 **真机 H100（vast.ai）** 与 **FlashGPU-Sim 模拟器（le2mon）** 的 L2 与 NoC 实测带宽，并自动扫描不同 `(f_ICNT, f_L2)` 频率档位的精度误差。

## 为什么这套算子能把“L2 带宽”和“NoC 带宽”区分开？

在真实 H100 上，SM 访问 L2 必须经过 NoC/Crossbar，因此不能孤立拔掉 NoC；但通过 **8 组正交微基准**（全部控制在 16 MiB ≪ 50 MiB L2 内，热身后 0% HBM miss），可以把各条通路的上限拆解清楚：

| 算子名 | 访问模式 | 测量的物理瓶颈 |
| --- | --- | --- |
| `l2_ldg_read` | `.cg`（绕过 L1）合并 `uint4` 读 | 普通 `LDG` 路径的 L2→SM 返回带宽（真机 ~7.3–8.5 TB/s；模拟器 SM 1 槽上限 8.36 TB/s） |
| `l2_ldg_write` | `.wb` 合并 `uint4` 写（L2 内命中） | Request-NoC（SM→L2）+ L2 写带宽 |
| `l2_ldg_rw` | 50% `.cg` 读 + 50% `.wb` 写并发 | **双向总带宽**：若显著高于纯读，说明瓶颈在单向 SM/NoC 端口；若持平，说明瓶颈在 L2 SRAM 端口 |
| `l2_cpasync_read` | `cp.async.cg` 16 B 异步拷贝到 SMEM | 异步拷贝路径 L2→SM 带宽（解锁双返回槽） |
| `l2_tma_read` | Hopper 2D TMA 8 KiB 块拷贝（4 级流水） | **真机 H100 最高 L2/NoC 读带宽**（目标 ~10–12 TB/s） |
| `noc_broadcast_read` | 所有 CTA 读同一 256 KiB 热区（`.cg`） | **L2 扇出 + NoC Reply 仲裁/广播能力**（直接暴露模拟器 1-iter iSLIP 热点冲突） |
| `noc_strided_read` | 4 KiB 跨页步长读（`.cg`） | **跨 L2 双分区 XBAR 带宽**（H100 两个 25 MiB L2 半区互联） |
| `hbm_cold_read` | 256 MiB 冷读（`.cg`） | 核验 vast.ai 租到的卡型（SXM5 ~3.0+ TB/s vs PCIe ~1.8 TB/s） |
| `clock_probe` | `clock64()` 依赖链 | 核验真机实际维持的 SM 频率（MHz） |

此外，`run_hw_h100.sh` 会自动检测 `ncu`（Nsight Compute）：如果 vast.ai 容器权限允许，还会直接采集 **硅片硬件计数器**（`lts__t_bytes.sum.per_second` = 真 L2 带宽，`l1tex__m_xbar2l1tex_read_bytes.sum.per_second` = 真 NoC XBAR→SM 带宽）。

## vast.ai 租卡建议（省钱且对齐校准配置）

1. **卡型**：选 **1× H100 SXM5 80GB**（132 SM、50 MiB L2、3.35 TB/s HBM3；尽量不要选 H100 PCIe 114 SM / 2.0 TB/s，否则 SM 数和时钟与我们的 SXM5 校准配置不一致）。
2. **镜像**：带 **CUDA 12.4 ~ 12.8**（`nvcc` 可用）的 Ubuntu/PyTorch 镜像即可。
3. **预计开机时间**：上传 + 编译 + 跑完所有测试 **仅需 1~2 分钟**，跑完立刻可关机。

## 运行命令

### 1. 真机 H100（vast.ai）
```bash
bash run_hw_h100.sh
```
结果保存在 `results_hw_h100/hw_results.json`（及可选 `ncu_*.csv`）。

### 2. 模拟器频率扫描（le2mon）
```bash
bash build.sh sim
python3 run_sim_sweep.py --launch --sim-root /home/zhangshuyi/FlashGPU_2GPU_HBM_Calibrated
# 等待完成后汇总：
python3 run_sim_sweep.py --collect --run-root ./sim_l2noc_runs
```

### 3. 自动生成“真机 vs 模拟器各频率档位”误差矩阵
```bash
python3 compare_hw_vs_sim.py \
  --hw results_hw_h100/hw_results.json \
  --sim sim_l2noc_runs/sim_results.json
```
