# SwarmArena 仿真平台安装与环境配置

**中文** | [English](INSTALL.en.md)

## 1. 环境要求

| 项目 | 建议配置 |
|---|---|
| Python | 3.10 或 3.11，使用独立虚拟环境 |
| 操作系统 | Windows 10/11 或 Ubuntu；WSL2 建议 Ubuntu 24.04 |
| 图形环境 | OpenGL 4.4 及以上，支持 GLSL 4.40 计算着色器 |
| 内存 | 至少 4 GB 可用内存，复杂场景可适当增加 |

项目的包名为 `swarm-rescue`，Python 导入名称为 `swarm_rescue`。依赖由 `pyproject.toml` 定义，包括 Arcade、OpenCV、NumPy、SciPy、Pandas、PyYAML、Matplotlib 和 PySide6 等。`dev` 扩展包含 pytest 等开发工具。

Lidar 与语义传感器支持 GPU 射线计算。OpenGL 计算着色器不可用时系统可回退至 CPU，仿真速度可能受到影响。

## 2. Windows PowerShell 安装

打开 PowerShell。首次使用时克隆仓库，再进入项目目录安装；已有本地源码时直接从项目根目录执行 Python 安装命令。

```powershell
git clone https://github.com/dust-creat/swarm-arena.git
Set-Location 'swarm-arena'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

使用 `-e` 安装使 `src/` 的修改立即进入运行环境。若需要激活虚拟环境，可以执行 `.\.venv\Scripts\Activate.ps1`，也可以像上面的命令一样直接调用该环境的 Python。

## 3. Linux、WSL2 与 macOS 安装

在 Linux 上根据系统安装 Python 虚拟环境、OpenGL 和 X11 相关库。以 Ubuntu 为例。

```bash
sudo apt install python3-venv python3-dev build-essential libgl1 libglib2.0-0 mesa-utils
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

对于没有显示器的 Linux 主机，安装虚拟显示服务。

```bash
sudo apt install xvfb
```

WSL2 使用宿主机显卡驱动提供图形支持。建议使用 Ubuntu 24.04 和 WSLg，并使用下列命令查看实际 OpenGL 渲染器。

```bash
glxinfo -B
```

若多显卡机器在 WSL2 中没有选中目标显卡，可使用 Mesa 的 `MESA_D3D12_DEFAULT_ADAPTER_NAME` 环境变量指定适配器名称中的一段。`nvidia-smi` 可检查 CUDA 设备，OpenGL 实际设备仍应从 `glxinfo -B` 或系统工具确认。

macOS 采用相同的虚拟环境安装步骤。其系统 OpenGL 不提供 GLSL 4.40 Compute Shader，因此通常使用 CPU 射线计算路径。

## 4. 验证环境

下列命令以 Windows PowerShell 为例，Linux 和 macOS 将解释器路径替换为 `.venv/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.tools.opengl_info
.\.venv\Scripts\python.exe -m swarm_rescue.launcher --help
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml
```

最后一条命令打开可视化仿真窗口。点击 Play/Pause 按钮可开始或暂停推进。更详细的运行方式见 [仿真运行与场景配置](doc/01-仿真运行与场景配置.md)。

## 5. 无头运行

Linux 服务器可使用虚拟 X11 显示器运行，保留仿真器所需的 OpenGL 上下文。

```bash
xvfb-run -a -s "-screen 0 1920x1080x24" .venv/bin/python -m swarm_rescue.launcher --headless -c config/competition_place_eval_plan.yml
```

启用无头模式后不打开交互窗口。建议通过状态文件和日志查看实验过程。

## 6. IDE 设置

- PyCharm 中选择项目根目录及 `.venv` 中的 Python 解释器，可将 `src/` 标记为 Sources Root。
- VS Code 中执行 Python: Select Interpreter，选择 `.venv` 内的解释器。必要时设置 `python.analysis.extraPaths` 为 `["src"]`。
- 开发和运行命令应使用同一虚拟环境。

## 7. 常见问题

| 现象 | 处理方法 |
|---|---|
| `ModuleNotFoundError: swarm_rescue` | 确认当前解释器，重新执行 `python -m pip install -e '.[dev]'` |
| 创建虚拟环境失败 | 确认 Python 已安装，Ubuntu 检查 `python3-venv` |
| 无法创建 OpenGL 上下文 | 检查显卡驱动、桌面会话或 X11 虚拟显示器 |
| 传感器计算较慢 | 用 `swarm_rescue.tools.opengl_info` 检查 OpenGL 版本和渲染器 |
| GPU 着色器兼容问题 | 在自定义地图创建 `ClosedPlayground(..., use_shaders=False)`，使用 CPU 射线计算 |
| Windows 安装编译依赖失败 | 优先选用 Python 3.10/3.11 和可用的二进制包，或切换至 WSL2 Linux 环境 |

## 8. 自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest
```

含 GUI 或 GPU 的测试需要可用的图形上下文。Linux 无显示器环境可在 `xvfb-run` 中运行。测试与模块扩展见 [系统架构与开发测试](doc/developers/05-系统架构与开发测试.md)。
