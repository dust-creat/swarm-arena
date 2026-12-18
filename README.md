# SwarmArena 无人机集群对抗仿真平台

本项目基于 Swarm-Rescue，提供二维无人机集群物理仿真环境，可用于开发和测试自主导航、传感器融合、环境建图、多机通信、任务分配以及目标投放与搬运算法。

仿真引擎使用 Python、Pymunk 和 Arcade，支持带惯性的运动、碰撞检测、带噪声的传感器、局部通信、动态目标及传感器失效区域。各无人机在每个仿真步读取观测、交换消息并输出控制指令。

## 1. 系统主要功能

| 功能 | 说明 |
|---|---|
| 场景加载 | 从 Python 地图类加载墙体、起始位置、处置中心和干扰区域 |
| 集群控制 | 为每架无人机配置独立控制器，并进行局部信息交换 |
| 环境探索与目标投放 | `place` 模式，探索环境、投放目标并输出位置与栅格地图 |
| 目标搜索与搬运 | `rescue` 模式，加载目标布局，搜索、抓取并搬运至处置中心 |
| 场景编辑 | 可视化绘制地图、布置目标，并导入、导出 JSON |
| 仿真监控 | 实时显示无人机、墙体、传感器射线、定位信息及通信 |
| 批量运行和回放 | YAML 场景配置、无头运行、状态录制、视频与统计分析 |

默认 `place` 控制器使用 Team627 的 `RedDrone`，实现多机建图与协同投放。其源码位于 `src/swarm_rescue/solutions/red/`，原有基础示例控制器仍可单独配置使用。

## 2. 快速启动（Windows PowerShell）

在项目根目录执行以下命令，创建独立环境并安装项目依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

启动内置的探索与投放场景。

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml
```

启动目标搬运场景并在窗口中交互添加目标。

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --manual-bomb-edit
```

左键添加目标、右键移除目标，按 `Enter` 确认编辑。若窗口处于暂停状态，点击 Play/Pause 按钮开始运行。默认配置启用状态录制，输出一般保存在 `results_swarm_rescue/`。

完整环境要求、Windows 与 Linux 安装方法见 [INSTALL.md](INSTALL.md)。

## 3. 操作与开发文档

| 文档 | 内容 |
|---|---|
| [01 仿真运行与场景配置](doc/01-仿真运行与场景配置.md) | 启动参数、界面操作、YAML 场景、目标布局及批量运行 |
| [02 无人机控制与接口](doc/02-无人机控制与接口.md) | 控制器结构、传感器 API、执行器、消息与建图 |
| [03 仿真结果与回放](doc/03-仿真结果与回放.md) | 状态录制、视频、运行统计及结果可视化 |
| [04 地图开发指南](doc/developers/04-地图开发指南.md) | 地图编辑器、图片转地图、地图类及地图注册 |
| [05 系统架构与开发测试](doc/developers/05-系统架构与开发测试.md) | 模块职责、扩展入口、开发调试与测试 |

## 4. 目录结构

```text
swarm-arena/
├── config/                 # YAML 仿真场景与输出配置
├── doc/                    # 操作及开发文档
├── examples/               # 传感器、控制、建图等独立示例
├── map_data/               # 地图源 JSON 与 PNG 图片
├── src/swarm_rescue/
│   ├── launcher.py         # 场景加载与仿真调度入口
│   ├── entry_point.py      # 控制器入口加载
│   ├── solutions/          # 无人机控制器与任务算法
│   ├── maps/               # 地图类及墙体定义
│   ├── simulation/         # 物理仿真、设备、GUI 与结果处理
│   ├── tools/              # 地图、目标编辑及数据工具
│   └── resources/          # 仿真图形资源
├── tests/                  # 自动化测试
├── INSTALL.md
└── pyproject.toml           # Python 项目及依赖配置
```

## 5. 基本开发流程

1. 建立 Python 环境，确认 OpenGL 与 GUI 可以正常运行。
2. 配置已有场景或使用地图编辑器创建新场景。
3. 在 `solutions/` 中实现控制器，并通过 `my_drone_eval.py` 注册。
4. 在 GUI 中观察运动、传感器、干扰区域和任务行为。
5. 使用无头运行、状态录制与回放开展重复实验，分析结果并调整算法。

仿真集成入口是 `python -m swarm_rescue.launcher`。所有后续命令均默认从仓库根目录执行。更多文档见 [doc/README.md](doc/README.md)。

基础仿真引擎源自 [Swarm-Rescue](https://github.com/emmanuel-battesti/swarm-rescue)，项目许可见 [LICENSE](LICENSE)。
