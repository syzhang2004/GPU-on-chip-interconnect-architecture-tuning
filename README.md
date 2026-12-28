# GPU on-chip interconnect architecture tuning

以 FlashGPU-Sim 为基础，研究 H100 上不同访存模式的带宽误差，调准 SM、片上互连和 L2 的时序模型。

## 实验入口

- [微基准与测量方法](l2_noc_benchmark/README.md) 包含 CUDA 算子、H100 实测结果和仿真扫频脚本。
- [H100 校准目录](H100-Calibrated/) 包含模拟器源码、校准脚本和历史数据。可从 [NoC 计数器](H100-Calibrated/noc-comparison.csv) 入手。

先对齐真机和仿真的工作集、预热次数、计时范围及有效字节数，再比较 LDG、TMA、stride 和 broadcast。对广播读，同时记录 L2 分片负载、pending hit 和请求与回复的排队周期，检验热点排队能否解释偏差。每次修改模型后复测全部算子，保留各算子的相对误差。

## 环境与来源

运行前检查 CUDA_INSTALL_PATH 和 TRITON_PYTHON。run_sim_sweep.py 的示例包含原服务器路径，使用 --sim-root 指向本机含 setup_environment 的模拟器目录。历史结果来自上游，迁移后尚未复测。

基线取自 [FlashGPU-Sim 快照](https://github.com/syzhang2004/FlashGPU-Sim/tree/8d2526507395f3e6467dd0cd53fcdde4cd68e781)，仅选取上述两个目录，后续独立维护。
