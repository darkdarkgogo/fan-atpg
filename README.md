# FAN 故障排序：训练一轮，独立测试

本项目使用原生 FAN Verilog/MDT 解析、ATPG、故障仿真和压缩，固定官方 DeepGate2 编码器提取特征，再训练 Actor-Critic PPO 选择主故障和排列 DTC 候选。

**训练默认只遍历训练集一轮，不加载测试集、不运行模型评估、不选择 best 模型。** 输出 `latest.pt`（恢复点）、`final.pt`（最后参数）和 `training_summary.json`（已有训练轨迹的汇总）。训练集原生 FAN 基线用于奖励计算，不在测试集上运行。需要测试时，另行调用测试命令。

## 数据

- 训练集：`configs/fan_train_full.json`，`datasets/verilog/full_train/` 内1024张组合子电路。ISCAS85 255张、ISCAS89 408张、ITC99 b17/b18/b19 子电路361张；由原 BENCH 离线转换到 `fan_primitives.mdt` 原语，不是 Nangate 综合训练集。
- 小规模训练检查：`configs/fan_train.json`，一张 c432 子电路。
- 默认测试目录为 `FAN_ATPG/netlist/iscas_test/`，采用 SmartATPG（DAC 2024）图 4 和表 1 中报告结果的 16 张电路（ISCAS85 9 张、ISCAS89 全扫描 7 张）。源 BENCH 文件名和 SHA-256 记录在网表中，FAN 建图和故障数见 [输入检查报告](validation/reports/test_inputs.json)。论文的 `s9234`、`s13207`、`s15850`、`s38584` 对应本地各自的 `.1` 扫描网表。[SmartATPG 论文](https://doi.org/10.1145/3649329.3656526)
- 测试输入会在测试时重新扫描目录；名称和数量没有白名单。可加入任意符合当前结构化语法和 MDT 库的 `.v/.sv` 网表，或用 `--manifest` 指定各电路自己的库和特征路径。
- `configs/fan_test.json` 是自动生成的目录快照，不是固定名单；增加文件后不需手工修改它。`configs/fan_test_smoke.json` 仅保留小规模接口检查示例。
- 旧五张 `_C` 组合验证电路及其原语转换版本已经删除，旧验证 manifest 已移除。

## Linux 训练

环境安装见 [LINUX.md](LINUX.md)。在项目根目录执行：

神经网络计算默认优先使用 CUDA，CPU 张量线程默认最多 8 个；需要安装匹配的 CUDA PyTorch/PyG。可显式指定 `DEVICE=cuda THREADS=8`，启动日志会显示实际设备。原生 FAN 求解使用 CPU。

```bash
PYTHON=python bash scripts/setup_fan_linux.sh
PYTHON=python bash scripts/prepare_fan_linux.sh
PYTHON=python bash scripts/train_fan_linux.sh runs/fan_train_once 1
```

前两个命令只构建和准备训练特征，第三个命令才开始训练。训练不读取测试文件，测试集的增加、更名或删除不会影响训练恢复。使用同一次运行的断点继续：

```bash
python -m fault_order_rl train --resume runs/fan_train_once/latest.pt
```

PowerShell 的 `run_fan_workflow.ps1` 默认也只执行1024张训练集的一轮训练。

### R1 与 R2 奖励对照

`--reward-mode r1` 只在 STC 完成后给终局奖励。默认的 `--reward-mode r2` 在中间步使用 `(-新增向量数 + alpha × 新检出等价故障数) / 初始等价故障数`，并在最后一步扣除已发放的中间奖励。两组在 `gamma=1` 时对同一轨迹的累计回报相同，Coverage 门槛均为 Native FAN 的已覆盖等价故障数。

Linux 上用同一份全量训练清单成对运行两组，并独立评估默认的 16 张测试电路：

```bash
PYTHON=python3 bash scripts/setup_fan_linux.sh
python3 scripts/compare_rewards_linux.py --rounds 3 --output runs/reward_ablation_full
```

重复同一条命令可以继续实验。查看 `summary.json`、`paired_by_seed.csv`、`paired_by_circuit.csv` 和 `training_curves.csv`，参数及结果口径见 [Linux 全量奖励对照](LINUX.md#全量-r1r2-奖励对照)。

### 检测奖励权重消融

用相同的种子和轮数分别训练 `alpha=0.1` 和 `alpha=0`。将 `validation_manifest` 指向独立评估集的 manifest。

```bash
validation_manifest=/path/to/validation.json
for seed in 14 15 16; do
  for alpha in 0.1 0; do
    run="runs/alpha-$alpha-seed-$seed"
    python -m fault_order_rl train --manifest configs/fan_train_full.json \
      --output "$run" --rounds 1 --seed "$seed" --alpha "$alpha" || exit 1
    python -m fault_order_rl test --checkpoint "$run/final.pt" \
      --manifest "$validation_manifest" --output "$run/test" || exit 1
  done
done
```

每个 `comparison_by_circuit.csv` 包含覆盖率是否达标、STC 前后向量数及 STC 删除数。对照两个模型的 Pattern 数时，按种子比较两组都满足 Native 覆盖率的电路。

## 独立测试

```bash
PYTHON=python bash scripts/test_fan_linux.sh runs/fan_train_once/final.pt
# 显式使用 GPU、8 个 CPU 张量线程
DEVICE=cuda THREADS=8 PYTHON=python bash scripts/test_fan_linux.sh runs/fan_train_once/final.pt
# 自定义测试目录、输出目录、MDT工艺库
PYTHON=python bash scripts/test_fan_linux.sh runs/fan_train_once/final.pt /data/test_v runs/custom_test /data/cells.mdt
```

等价 Python 命令：

```bash
python -m fault_order_rl test --checkpoint runs/fan_train_once/final.pt \
  --test-dir FAN_ATPG/netlist/iscas_test --library FAN_ATPG/techlib/mod_nangate45.mdt \
  --output runs/fan_test
```

测试命令自动发现网表、准备或复用特征，然后在这些电路上比较原生 FAN 和最终模型。它只写测试报告、排序和向量，不更新模型，也不选择模型。`--manifest` 可替代目录发现。缓存按测试目录、库及源内容区分，允许不同目录的电路同名。首次测试需要生成相应 DeepGate2 特征。ISCAS89 网表沿用源数据已切开的全扫描单帧视图，扫描状态端口以普通输入和输出表示。转换把超过四输入的门拆为逻辑等价的小门，并为直通输入的输出端加缓冲。FAN 按转换后的网表统计故障。原 [ITC99 网表](datasets/itc99_nangate45/README.md) 可通过 `--test-dir FAN_ATPG/netlist/test` 单独测试。

只检查输入格式和原生图/故障目录，不测试模型：

```bash
python validation/check_test_inputs.py
```

## 特征与扫描语义

`Verilog + MDT → FAN 原生原语图 → 保留输出锚点的 AIG → 固定 DeepGate2 → 257维故障特征 → 515维 PPO 输入`。

DeepGate2 的源码和预训练权重按 SHA256 严格检查，训练期间冻结。故障特征为 `[接收门输出锚点hf(128), 驱动线锚点hf(128), SA值(1)]`；GO 两个向量相同。PPO 只更新后端 Actor-Critic。

组合网表及完整单扫描链、单帧捕获均支持。DFF 的 Q/D 分别映射为状态输入和下一状态输出，保留原 gate ID、引脚及扫描链元数据。捕获网表 RN/SN 必须显式绑到 LOGIC1_X1；相应原始功能网表另存于 `raw/`。不跨 DFF 做 GNN 消息传递，也不做多周期或部分扫描 ATPG。

当前支持 INV/BUF、2–4输入 AND/NAND/OR/NOR、2–3输入 XOR/XNOR 和精确二值常量。未知/高阻、锁存器、普通非扫描 DFF、复合 MUX 及非法驱动/组合环明确报错。支持的是命名引脚的扁平门级网表，不是行为级 RTL。

全扫描/常量电路统计精确未折叠功能数据故障，扫描移位、时钟、SE/SI 等协议故障从分子分母同时排除。检测覆盖率只计真正检测；原生搜索上限导致的未解决故障保持 aborted。

## 结果、检查与源码

训练 checkpoint schema 为10，求解协议为 `fan_verilog_fullscan_v3`。旧 schema9及更早模型不能直接继续训练；DeepGate2 权重仍复用。跨机器恢复还要求求解器二进制、数据和依赖身份一致。

```bash
python -m pytest tests -q
# 可选：独立核对已保存的训练向量，不重新运行模型
python validation/verify_run.py --run runs/fan_train_once --train-manifest configs/fan_train_full.json
```

`FAN_ATPG/` 与 `third_party/python-deepgate/` 都是当前仓库内的普通源码目录。此前 GitHub 看不到源码，是因为它们被误记录为160000 gitlink，且没有 `.gitmodules`，不是 `.gitignore` 忽略了源码。本次已移除子仓库关联；内层 Git 元数据备份于忽略的 `tmp/git-repository-backups/20261123/`。仅保留根目录一个活动仓库，不再依赖 submodule 初始化。构建产物和运行结果继续忽略。

FAN 的原始说明与许可证见 `FAN_ATPG/README.md`、`FAN_ATPG/LICENSE`；DeepGate2 来源与许可证保留在对应目录。旧的2026-11-20验证/best实验文档属于历史记录，当前行为以本页和 Linux 指南为准。
