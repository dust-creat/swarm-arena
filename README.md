# SwarmArena

**中文** | [English](README.en.md)

**多无人机自主协同算法与二维对抗仿真实验平台。**

SwarmArena 是以 TeamMystery 红方自主算法为核心的多无人机集群仿真实验项目。项目研究多架无人机如何在未知障碍环境、带噪声的传感器观测、GPS 失效和局部通信中断条件下，独立感知、共享地图、协同探索并完成仿真投放任务。每架无人机运行同一套控制器，通过自身编号、局部观测与接收到的消息建立独立决策状态。

项目包含两部分相互连接的技术体系。原创红方算法主体位于 [`src/swarm_rescue/solutions/red/`](src/swarm_rescue/solutions/red/)，共包含 44 个 Python 源码文件；仿真平台基于 Swarm-Rescue，提供物理与感知仿真、场景工具、运行配置、可视化与结果分析，使集群算法能够在可复现的环境中开发及验证。默认投放任务加载 `RedDrone` 控制器。

## 算法实现目标

红方自主协同算法面向具有时间约束、观测噪声和局部通信限制的二维仿真环境，围绕四项任务目标开展协同决策与实验评价。

1. **限时协同探索**。在给定的仿真步数与实际运行时间预算内，通过多无人机协作尽可能完成未知环境的探索任务。
2. **多干扰环境下的高质量地图重建**。综合利用传感器观测与多机地图融合，在定位误差、测量噪声、设备失效及通信中断等因素影响下，尽可能准确、完整地重建场景墙体与障碍物地图。
3. **虚拟目标布局的搜索与搬运评价**。将仿真中目标的发现难度与获取难度作为任务布局的评价维度，通过参考搬运模式的实验结果判断虚拟任务表现。
4. **虚拟任务的障碍物覆盖评价**。基于仿真器定义的覆盖区域，评价布局对计分墙体及墙类障碍物的有效覆盖程度，以整体覆盖率作为任务表现指标。

四项目标在同一仿真任务周期内进行综合评价，红方框架通过自主探索、鲁棒建图、通信协调和分布式任务执行实现各模块协作。

> **MIT 开源许可与二次开发署名要求**　复制、修改或再分发 TeamMystery 红方算法的副本或实质性部分时，必须保留 [LICENSE](LICENSE) 中完整的 TeamMystery（dust-creat）版权声明（含 [SwarmArena 原始仓库](https://github.com/dust-creat/swarm-arena) 链接）和 MIT 许可声明。发布衍生项目需注明原始项目来源。署名及引用格式见[二次开发与引用](#9-二次开发与引用)。

## 1. 核心算法实现

| 模块 | 实现特点 |
|---|---|
| 多传感器定位 | 联合估计二维位姿与 GPS、罗盘的相关噪声偏差，融合里程计和 Lidar 墙体、扫描约束，应对绝对定位失效 |
| 图优化 SLAM | 局部位姿图、稀疏绝对观测、扫描匹配、单机与跨机约束，配合历史变形检查和独立扫描验证 |
| 双地图建图 | 导航使用粗粒度概率栅格，建图输出独立维护像素级墙体置信度；图优化通过扫描回放一致更新两类地图 |
| 多机地图融合 | 地图证据保留来源、版本与坐标代次，使用压缩快照、增量图块交换、去重和断链后的重传机制 |
| 协同探索 | 8 机区域责任划分、基于预测观测收益和可达路径代价的前沿目标选择，抑制重复探索与频繁目标切换 |
| 自主导航 | D* Lite 增量路径修复、JPS-X 搜索、窄通道路径细化、Lidar 局部运动约束与碰撞保护 |
| **分布式仿真投放策略** | 单机独立规划、融合地图与虚拟场景联合评价、主任务及备用候选、库存约束和多机状态同步 |
| 闭环任务执行 | 基于实际库存反馈确认仿真动作，维护任务账本并按执行状态更新计划 |
| 集群收敛与地图输出 | 完成状态逐跳传播，按地图覆盖与完整性选举输出节点，支持地图后处理和时间约束下的结束流程 |

详细原理、算法公式、调用关系和 44 个模块职责见 **[红方自主算法架构与实现](doc/06-红方自主算法架构与实现.md)**。

默认 `Map10t3` 场景采用 8 机独立规划模式，每机初始库存为 2 个虚拟投放目标。红方控制器根据仿真时序与实际观测生成计划，统一处理墙体覆盖评价、搬运模式参考评价、主任务与备用候选以及执行确认。完整配置、计划数据格式与协同机制见 [分布式仿真投放策略与任务执行](doc/06-红方自主算法架构与实现.md#10-分布式仿真投放策略与任务执行)。

**联合评价机制**融合墙体观测、导航栅格和蓝方搬运仿真参考信息，并由平台分别记录建图、虚拟覆盖、任务完成、参考搬运及时间指标。详细算法原理、模块数据流与仿真分项评价见 [联合评价机制的原理与实现](doc/06-红方自主算法架构与实现.md#102-联合评价机制的原理与实现)。

## 2. 总体架构

```mermaid
flowchart TD
    SIM[二维物理仿真环境] --> SENSOR[传感器观测快照]
    SENSOR --> EKF[偏差增强 EKF 与 Lidar 定位]
    EKF --> SLAM[局部图优化 SLAM]
    SLAM --> NAV[导航概率栅格]
    SLAM --> WALL[高分辨率墙体证据]
    NAV <--> COMM[多机消息与地图融合]
    WALL <--> COMM
    NAV --> EXP[探索目标选择]
    NAV --> MISSION[分布式任务管理]
    WALL --> MISSION
    COMM --> EXP
    COMM --> MISSION
    EXP --> PATH[D* Lite / JPS-X 路径规划]
    MISSION --> PATH
    PATH --> CTRL[局部跟踪与碰撞保护]
    CTRL --> ACT[仿真运动与投放指令]
    ACT --> SIM
    MISSION --> FIN[完成共识与输出选举]
    COMM --> FIN
    WALL --> FIN
    FIN --> OUT[布局 JSON / 全分辨率栅格地图 / 回放]
```

红方控制器入口为 [`RedDrone`](src/swarm_rescue/solutions/red/drone.py)。启动器解析场景配置并创建无人机实例，`control()` 每步完成观测更新、通信与任务协调、导航控制及结果确认，`define_message_for_all()` 负责向通信范围内的无人机广播状态。

## 3. 仿真平台

平台以 Pymunk 计算二维运动和碰撞，使用 Arcade 管理图形和传感器射线计算。无人机控制器通过 `DroneAbstract` 取得观测、收发消息并输出动作，平台统一推进物理状态以及记录运行过程。

| 平台能力 | 实现模块及功能 |
|---|---|
| 场景管理 | `launcher.py` 与 YAML 配置加载地图、任务模式、无人机数量、特殊区域及运行上限 |
| 物理与感知 | `simulation/drone/`、`ray_sensors/` 模拟带惯性的运动、噪声传感器、局部通信与设备失效 |
| 地图与目标编辑 | `maps/`、`map_data/`、`tools/` 支持手写地图类、PNG／JSON 转换、图形化编辑和目标布局导入导出 |
| 图形运行与批量实验 | `GuiSR` 支持实时查看无人机及射线，也支持无头执行和多轮场景 |
| 任务模式 | `place` 用于红方环境探索和仿真目标投放；`rescue` 提供目标搜索与搬运实验能力 |
| 实验记录与评估 | `simulation/reporting/` 保存状态 `.npz`、布局 JSON、栅格地图、分析图与运行统计，支持回放 |

平台模块与扩展接口详见 [系统架构与开发测试](doc/developers/05-系统架构与开发测试.md)。自定义环境的方法见 [地图开发指南](doc/developers/04-地图开发指南.md)。

## 4. 仿真验证

以下结果来自集成到当前仓库后的单轮实际仿真运行，场景为 `Map10t3`，启用了无 GPS 区与无通信区，并使用限制真值访问的运行选项。控制器根据传感器、公开场景参数及通信数据自主决策。

| 指标 | 单轮实测 |
|---|---:|
| 无人机数量 | 8 |
| 仿真投放任务完成数量 | **16/16** |
| 墙体建图得分 | **97.7%** |
| 轨迹探索率 | **98.3%** |
| 仿真覆盖指标 | 72.0% |
| 无人机损失 | 0/8 |
| 实际仿真步数 | 2182 |
| 实际运行用时 | 138 s |

![Map10t3 的真实地图、SwarmArena 输出地图与逐像素评估视图](doc/assets/map10t3-mapping-result.png)

图中从左到右依次为仿真器真实墙体、SwarmArena 的融合建图输出和逐像素评估结果。绿色区域为成功覆盖的真实墙面，蓝灰、红色区域分别反映漏检和超出允许位置误差的部分。本次输出的地图指标为 0.9769。实验指标受地图、传感器噪声、初始朝向和计算环境影响。

## 5. 快速运行红方算法

进入项目根目录，执行以下 PowerShell 命令建立 Python 环境（推荐 Python 3.10 或 3.11，并使用 OpenGL 4.4+）。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

运行默认红方场景。

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml --competition
```

可通过 `L`、`S`、`P`、`C` 在仿真窗口中查看激光雷达、语义感知、GPS 与通信信息。需要无头运行时追加 `--headless`。回合结束后可在 `results_swarm_rescue/` 查看目标布局、栅格地图、对比图和 `.npz` 回放。

| 默认场景 | 参数 |
|---|---|
| 地图 | `Map10t3`，1800 × 1200 px |
| 无人机与模拟任务库存 | 8 架，每机 2 个 |
| 感知 | Lidar 360° / 181 射线 / 200 px；语义传感器 360° / 35 射线 / 100 px |
| 通信与设备失效 | 150 px 通信半径，启用无 GPS 与无通信区域 |
| 运行限制 | 每轮 5400 仿真步或 180 s，配置默认运行两轮 |

平台还可通过地图编辑器创建实验环境，并使用搬运模式加载已有目标布局。

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.tools.map_wall_editor
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --manual-bomb-edit
```

## 6. 源码组织

```text
src/swarm_rescue/solutions/
├── my_drone_eval.py          # 模式入口，place 加载 RedDrone
└── red/
    ├── drone.py              # 单机控制循环与红方任务状态调度
    ├── sensing.py            # 不可变传感器快照
    ├── blue_reference_core.py # 复用的通用定位、导航与控制基础
    ├── lidar_localization.py  # Lidar 辅助定位
    ├── graph_slam.py          # 图优化前后端接口
    ├── pose_graph.py          # SE(2) 位姿图与鲁棒求解
    ├── slam_mapping.py        # 扫描存档、地图重建与提交
    ├── slam_navigation.py     # 来源独立的导航地图
    ├── mapping.py             # 概率栅格与像素级证据
    ├── red_mapping_grid.py    # 高分辨率映射接口
    ├── fusion.py              # 分布式图块融合
    ├── exploration_value.py   # 信息收益与前沿评价
    ├── dstar_lite.py          # 增量路径规划
    ├── jps_x.py               # 保守剪枝跳点搜索
    ├── local_motion.py        # 局部通道跟踪与运动约束
    ├── communication.py       # 通信状态恢复与同步
    ├── local_deployment.py    # 分布式仿真任务生成
    ├── global_placement.py    # 模拟场景任务规划器
    ├── mission.py             # 执行控制与库存确认
    ├── finishing.py           # 集群完成状态汇总
    └── submission.py          # 输出选举与地图后处理
```

其余算法模块配合上述核心，在 [算法实现文档](doc/06-红方自主算法架构与实现.md) 中有完整索引。`simulation/`、`maps/`、`tools/` 提供可复用的实验环境、地图构建和数据分析能力。

## 7. 文档

| 内容 | 文档 |
|---|---|
| **红方算法技术说明** | [06 红方自主算法架构与实现](doc/06-红方自主算法架构与实现.md) |
| 环境安装 | [INSTALL.md](INSTALL.md) |
| 场景运行与配置 | [01 仿真运行与场景配置](doc/01-仿真运行与场景配置.md) |
| 无人机控制与传感器 | [02 无人机控制与接口](doc/02-无人机控制与接口.md) |
| 结果与回放 | [03 仿真结果与回放](doc/03-仿真结果与回放.md) |
| 地图开发 | [04 地图开发指南](doc/developers/04-地图开发指南.md) |
| 仿真引擎开发 | [05 系统架构与开发测试](doc/developers/05-系统架构与开发测试.md) |

## 8. 项目基础

红方算法由 TeamMystery 开发，原始通用自主控制组件在 `blue_reference_core.py` 中复用，并在其上实现红方专用的地图、协作和仿真任务机制。物理仿真基础源自 [Swarm-Rescue](https://github.com/emmanuel-battesti/swarm-rescue)。项目许可见 [LICENSE](LICENSE)。

## 9. 二次开发与引用

SwarmArena 采用 [MIT 开源许可](LICENSE)。该许可的通知保留条件适用于软件的所有副本或实质性部分，包括包含相关代码的修改版本。基于 TeamMystery 红方算法开展二次开发、集成或再分发时，**必须完整保留 TeamMystery（dust-creat）的版权声明、版权声明中的原始 GitHub 仓库链接，以及 MIT 许可声明**。

项目在 [NOTICE](NOTICE) 中进一步说明署名要求，红方算法目录内同时提供独立的 [LICENSE](src/swarm_rescue/solutions/red/LICENSE) 和 [NOTICE](src/swarm_rescue/solutions/red/NOTICE)，各源码文件均标注 SPDX 许可证与版权来源。分发含红方代码的项目时，应随代码保留这些许可及版权信息，亦须保留适用的上游版权和许可声明。发布的衍生项目请在 README 或相关技术文档中清晰注明来源；用于论文和研究报告时请使用本仓库提供的引用格式。

推荐采用以下署名格式。

```markdown
本项目基于 TeamMystery 的 [SwarmArena](https://github.com/dust-creat/swarm-arena)
多无人机自主协同算法与二维仿真实验平台进行二次开发。
```

学术论文、技术报告或研究工作可使用以下 BibTeX 引用。

```bibtex
@software{swarm_arena_teammystery,
  author = {{TeamMystery}},
  title  = {SwarmArena: Multi-UAV Autonomous Coordination and Simulation Platform},
  year   = {2026},
  url    = {https://github.com/dust-creat/swarm-arena}
}
```

仓库提供标准化的 [CITATION.cff](CITATION.cff)，便于 GitHub 及文献管理工具生成软件引用。原始仓库为 [dust-creat/swarm-arena](https://github.com/dust-creat/swarm-arena)。
