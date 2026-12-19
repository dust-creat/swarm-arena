# SwarmArena Simulation Platform Installation and Environment Setup

[中文](INSTALL.md) | **English**

## 1. Environment Requirements

| Item | Recommended configuration |
|---|---|
| Python | 3.10 or 3.11, in a dedicated virtual environment |
| Operating system | Windows 10/11 or Ubuntu; Ubuntu 24.04 is recommended for WSL2 |
| Graphics | OpenGL 4.4 or later, with GLSL 4.40 compute shader support |
| Memory | At least 4 GB available RAM; more may be needed for complex scenarios |

The distribution package is named `swarm-rescue`, and its Python import name is `swarm_rescue`. Dependencies are defined in `pyproject.toml`, including Arcade, OpenCV, NumPy, SciPy, Pandas, PyYAML, Matplotlib, and PySide6. The `dev` extra includes development tools such as pytest.

LiDAR and semantic sensors support GPU ray computation. If OpenGL compute shaders are unavailable, the system can fall back to the CPU, which may affect simulation performance.

## 2. Windows PowerShell Installation

Open PowerShell. On first use, clone the repository and enter its directory to install the project. If the source is already available locally, run the Python installation commands directly from the project root.

```powershell
git clone https://github.com/dust-creat/swarm-arena.git
Set-Location 'swarm-arena'
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

Editable installation with `-e` makes changes to `src/` immediately available to the running environment. You can activate the virtual environment with `.\.venv\Scripts\Activate.ps1`, or directly invoke its Python interpreter as in the commands above.

## 3. Linux, WSL2, and macOS Installation

On Linux, install the Python virtual environment, OpenGL, and X11 libraries appropriate to your system. For Ubuntu, use the following commands.

```bash
sudo apt install python3-venv python3-dev build-essential libgl1 libglib2.0-0 mesa-utils
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
```

For Linux hosts without a display, install a virtual display server.

```bash
sudo apt install xvfb
```

WSL2 uses the host GPU driver for graphics support. Ubuntu 24.04 and WSLg are recommended. Use the following command to inspect the actual OpenGL renderer.

```bash
glxinfo -B
```

If WSL2 on a multi-GPU machine does not select the intended adapter, use Mesa's `MESA_D3D12_DEFAULT_ADAPTER_NAME` environment variable to specify a substring of the adapter name. `nvidia-smi` can check CUDA devices. Confirm the actual OpenGL device with `glxinfo -B` or system tools.

On macOS, follow the same virtual environment installation steps. Its built-in OpenGL does not provide GLSL 4.40 compute shaders, so ray calculations typically use the CPU path.

## 4. Verify the Environment

The following commands use Windows PowerShell. On Linux and macOS, replace the interpreter path with `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.tools.opengl_info
.\.venv\Scripts\python.exe -m swarm_rescue.launcher --help
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml
```

The last command opens a visualization window. Click the Play/Pause button to start or pause simulation advancement. For more details, see [Simulation Operation and Scenario Configuration](doc/01-simulation-operation-and-scenario-configuration.en.md).

## 5. Headless Operation

Linux servers can run with a virtual X11 display, retaining the OpenGL context required by the simulator.

```bash
xvfb-run -a -s "-screen 0 1920x1080x24" .venv/bin/python -m swarm_rescue.launcher --headless -c config/competition_place_eval_plan.yml
```

Headless mode runs without opening an interactive window. Use recorded states and logs to inspect the experiment.

## 6. IDE Configuration

- In PyCharm, select the project root and the Python interpreter in `.venv`. You can mark `src/` as Sources Root.
- In VS Code, run Python: Select Interpreter and select the interpreter in `.venv`. If necessary, set `python.analysis.extraPaths` to `["src"]`.
- Use the same virtual environment for development and runtime commands.

## 7. Troubleshooting

| Symptom | Suggested action |
|---|---|
| `ModuleNotFoundError: swarm_rescue` | Check the active interpreter and rerun `python -m pip install -e '.[dev]'` |
| Virtual environment creation fails | Check that Python is installed; on Ubuntu, check `python3-venv` |
| OpenGL context cannot be created | Check the GPU driver, desktop session, or virtual X11 display |
| Slow sensor calculations | Check the OpenGL version and renderer using `swarm_rescue.tools.opengl_info` |
| GPU shader compatibility issues | Create `ClosedPlayground(..., use_shaders=False)` in a custom map to use CPU ray computation |
| Compiling installation dependencies fails on Windows | Prefer Python 3.10/3.11 and available binary packages, or use a WSL2 Linux environment |

## 8. Automated Testing

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests involving the GUI or GPU require an available graphics context. On a headless Linux host, run them with `xvfb-run`. See [System Architecture and Development Testing](doc/developers/05-system-architecture-and-development.en.md) for testing and module extensions.
