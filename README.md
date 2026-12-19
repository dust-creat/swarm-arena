# SwarmArena

**English** | [简体中文](README.zh.md)

**A multi-UAV autonomous cooperation algorithm and 2D adversarial simulation platform.**

SwarmArena is a multi-UAV simulation and experimentation project built around TeamMystery's red-side autonomous algorithm. It investigates how multiple drones independently perceive their surroundings, share maps, explore cooperatively, and complete simulated deployment tasks in unknown environments with obstacles, noisy measurements, GPS outages, and intermittent local communication. Each drone runs the same controller, maintaining an independent decision-making state based on its identifier, local observations, and received messages.

The project consists of two interconnected technical systems. The original red-side algorithm is located in [`src/swarm_rescue/solutions/red/`](src/swarm_rescue/solutions/red/) and contains 44 Python source files. Built on Swarm-Rescue, the simulation platform provides physics and sensor simulation, scenario tools, runtime configurations, visualization, and result analysis, allowing swarm algorithms to be developed and evaluated in reproducible environments. Deployment tasks load the `RedDrone` controller by default.

## Algorithm Objectives

The red-side autonomous coordination algorithm operates in a 2D simulation environment with time constraints, noisy observations, and intermittent local communication. Its collaborative decision-making and experimental evaluation are organized around four objectives.

1. **Time-bounded cooperative exploration.** Use multi-UAV collaboration to maximize exploration completeness in an unknown environment within the configured simulation-step and wall-clock budgets.
2. **Robust, high-quality map reconstruction.** Integrate sensor observations and multi-robot map fusion to reconstruct scene walls and obstacles as accurately and completely as possible despite localization errors, measurement noise, device outages, and communication interruptions.
3. **Virtual target search and retrieval evaluation.** Use target discoverability and retrieval difficulty as evaluation dimensions for simulated layouts, assessing virtual task performance through reference carrying-mode experiments.
4. **Virtual task obstacle coverage evaluation.** Evaluate effective coverage of scored walls and wall-like obstacles within simulator-defined coverage regions, using overall coverage as a task performance metric.

All four objectives are evaluated within the same simulation task cycle. The red-side framework coordinates its modules through autonomous exploration, robust mapping, communication coordination, and distributed task execution.

> **MIT open-source license and attribution requirements for derivative work.** When copying, modifying, or redistributing copies or substantial portions of TeamMystery's red-side algorithm, you must retain the complete TeamMystery (dust-creat) copyright notice, including the [original SwarmArena repository](https://github.com/dust-creat/swarm-arena) link, and the MIT permission notice in [LICENSE](LICENSE). Published derivative projects must acknowledge the original source. Attribution and citation formats are provided in [Derivative Work and Citation](#9-derivative-work-and-citation).

## 1. Core Algorithm Implementation

| Module | Implementation features |
|---|---|
| Multisensor localization | Joint estimation of 2D pose and correlated GPS and compass noise biases, combining odometry with LiDAR wall and scan constraints to handle absolute localization outages |
| Graph-based SLAM | Local pose graphs, sparse absolute observations, scan matching, intra-robot and cross-robot constraints, historical deformation checks, and independent scan validation |
| Dual-map mapping | Navigation uses a coarse probabilistic grid, while map output independently maintains pixel-level wall confidence. Graph optimization updates both representations consistently through scan replay |
| Multi-robot map fusion | Source, version, and coordinate epoch tracking with compressed snapshots, incremental tile exchange, deduplication, and retransmission after communication outages |
| Cooperative exploration | Eight-drone regional responsibility assignment and frontier selection based on predicted observation gain and reachable path cost, reducing duplicated exploration and frequent goal changes |
| Autonomous navigation | D* Lite incremental path repair, JPS-X search, narrow-passage path refinement, LiDAR-based local motion constraints, and collision protection |
| **Distributed simulated deployment strategy** | Independent per-drone planning, joint evaluation of fused maps and virtual scenarios, primary and reserve candidates, inventory constraints, and multi-drone state synchronization |
| Closed-loop task execution | Confirms simulated actions from actual inventory feedback, maintains the task ledger, and updates plans according to execution state |
| Swarm convergence and map output | Multi-hop propagation of completion state, output-node election based on map coverage and completeness, map post-processing, and time-constrained termination |

See **[Red-Side Autonomous Algorithm Architecture and Implementation](doc/06-red-side-algorithm-architecture.en.md)** for detailed principles, mathematical formulations, call relationships, and the responsibilities of all 44 modules.

The default `Map10t3` scenario uses eight independently planning drones, each with an initial inventory of two virtual deployment targets. The red-side controller generates plans from simulation timing and actual observations, integrating wall coverage evaluation, carrying-mode reference evaluation, primary and reserve candidates, and execution confirmation. See [Distributed Simulated Deployment Strategy and Task Execution](doc/06-red-side-algorithm-architecture.en.md#10-distributed-simulated-deployment-strategy-and-task-execution) for the full configuration, plan data format, and coordination mechanisms.

The **joint evaluation mechanism** integrates wall observations, navigation grids, and blue-side carrying simulation reference information. The platform separately records mapping, virtual coverage, task completion, reference carrying, and time metrics. See [Principles and Implementation of Joint Evaluation](doc/06-red-side-algorithm-architecture.en.md#102-principles-and-implementation-of-joint-evaluation) for the principles, module data flow, and simulation component metrics.

## 2. Overall Architecture

```mermaid
flowchart TD
    SIM[2D physics simulation] --> SENSOR[Sensor observation snapshot]
    SENSOR --> EKF[Bias-augmented EKF and LiDAR localization]
    EKF --> SLAM[Local graph-based SLAM]
    SLAM --> NAV[Probabilistic navigation grid]
    SLAM --> WALL[High-resolution wall evidence]
    NAV <--> COMM[Inter-robot messages and map fusion]
    WALL <--> COMM
    NAV --> EXP[Exploration goal selection]
    NAV --> MISSION[Distributed task management]
    WALL --> MISSION
    COMM --> EXP
    COMM --> MISSION
    EXP --> PATH[D* Lite / JPS-X path planning]
    MISSION --> PATH
    PATH --> CTRL[Local tracking and collision protection]
    CTRL --> ACT[Simulated motion and deployment commands]
    ACT --> SIM
    MISSION --> FIN[Completion consensus and output election]
    COMM --> FIN
    WALL --> FIN
    FIN --> OUT[Layout JSON / full-resolution grid map / replay]
```

The red-side controller entry point is [`RedDrone`](src/swarm_rescue/solutions/red/drone.py). The launcher parses the scenario configuration and creates drone instances. At every step, `control()` updates observations, coordinates communication and tasks, performs navigation control, and confirms results. `define_message_for_all()` broadcasts state to drones within communication range.

## 3. Simulation Platform

The platform uses Pymunk to calculate 2D motion and collisions, and Arcade to manage graphics and sensor ray computation. Drone controllers obtain observations, exchange messages, and issue actions through `DroneAbstract`. The platform advances physics and records the execution process centrally.

| Platform capability | Implementation modules and functions |
|---|---|
| Scenario management | `launcher.py` and YAML configurations load maps, task modes, fleet size, special zones, and execution limits |
| Physics and perception | `simulation/drone/` and `ray_sensors/` simulate motion with inertia, noisy sensors, local communication, and device outages |
| Map and target editing | `maps/`, `map_data/`, and `tools/` support map class development, PNG/JSON conversion, graphical editing, and layout import/export |
| Graphical execution and batch experiments | `GuiSR` supports real-time visualization of drones and sensor rays, headless execution, and multi-round scenarios |
| Task modes | `place` supports red-side exploration and simulated target deployment; `rescue` supports target-search and transport experiments |
| Experiment recording and evaluation | `simulation/reporting/` saves state `.npz` files, layout JSON, grid maps, analysis images, and runtime statistics, with replay support |

See [System Architecture and Development Testing](doc/developers/05-system-architecture-and-development.en.md) for platform modules and extension interfaces, and [Map Development Guide](doc/developers/04-map-development.en.md) for custom environments.

## 4. Simulation Validation

The following results come from one actual simulation run after integration into this repository. The scenario was `Map10t3`, with GPS-denied and communication-denied zones enabled and the option restricting ground-truth access active. The controller made autonomous decisions using sensors, public scenario parameters, and communication data.

| Metric | Measured result in one run |
|---|---:|
| Number of drones | 8 |
| Simulated deployment tasks completed | **16/16** |
| Wall mapping score | **97.7%** |
| Trajectory exploration rate | **98.3%** |
| Simulated coverage metric | 72.0% |
| Drone losses | 0/8 |
| Simulation steps executed | 2182 |
| Actual runtime | 138 s |

![Ground-truth map of Map10t3, SwarmArena's output map, and pixel-level evaluation view](doc/assets/map10t3-mapping-result.png)

From left to right, the figure shows the simulator's ground-truth walls, SwarmArena's fused mapping output, and the pixel-level evaluation. Green indicates successfully covered ground-truth wall surfaces. Blue-gray and red indicate missed detections and errors beyond the permissible positional tolerance, respectively. The mapping metric for this run was 0.9769. Results vary with the map, sensor noise, initial headings, and computing environment.

## 5. Quick Start: Run the Red-Side Algorithm

From the project root, execute the following PowerShell commands to set up the Python environment (Python 3.10 or 3.11 and OpenGL 4.4+ are recommended).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
```

Run the default red-side scenario.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml --competition
```

Use `L`, `S`, `P`, and `C` in the simulation window to display LiDAR, semantic sensing, GPS, and communication information. Append `--headless` for headless operation. After a round finishes, target layouts, grid maps, comparison images, and `.npz` replay files are available in `results_swarm_rescue/`.

| Default scenario | Parameters |
|---|---|
| Map | `Map10t3`, 1800 × 1200 px |
| Fleet and simulated task inventory | 8 drones, 2 units each |
| Perception | LiDAR: 360°, 181 rays, 200 px; semantic sensor: 360°, 35 rays, 100 px |
| Communication and device outages | 150 px communication radius; GPS-denied and communication-denied zones enabled |
| Execution limits | 5400 simulation steps or 180 s per round; two rounds by default |

The platform also supports creating experimental environments with the map editor and loading existing target layouts in transport mode.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.tools.map_wall_editor
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --manual-bomb-edit
```

## 6. Source Code Organization

```text
src/swarm_rescue/solutions/
├── my_drone_eval.py          # Mode entry point; place loads RedDrone
└── red/
    ├── drone.py              # Per-drone control loop and red-side task scheduling
    ├── sensing.py            # Immutable sensor snapshots
    ├── blue_reference_core.py # Reused general localization, navigation, and control foundation
    ├── lidar_localization.py  # LiDAR-assisted localization
    ├── graph_slam.py          # Graph-SLAM front-end and back-end interfaces
    ├── pose_graph.py          # SE(2) pose graph and robust optimization
    ├── slam_mapping.py        # Scan archiving, map reconstruction, and commit
    ├── slam_navigation.py     # Source-separated navigation map
    ├── mapping.py             # Probabilistic grid and pixel-level evidence
    ├── red_mapping_grid.py    # High-resolution mapping interface
    ├── fusion.py              # Distributed tile fusion
    ├── exploration_value.py   # Information gain and frontier evaluation
    ├── dstar_lite.py          # Incremental path planning
    ├── jps_x.py               # Jump-point search with conservative pruning
    ├── local_motion.py        # Local corridor tracking and motion constraints
    ├── communication.py       # Communication recovery and synchronization
    ├── local_deployment.py    # Distributed simulated task generation
    ├── global_placement.py    # Simulated scenario task planner
    ├── mission.py             # Execution control and inventory confirmation
    ├── finishing.py           # Swarm completion-state aggregation
    └── submission.py          # Output election and map post-processing
```

The remaining algorithm modules complement the components above and are fully indexed in the [algorithm implementation document](doc/06-red-side-algorithm-architecture.en.md). `simulation/`, `maps/`, and `tools/` provide reusable experimental environments, map creation, and data analysis capabilities.

## 7. Documentation

| Topic | Document |
|---|---|
| **Red-side algorithm technical documentation** | [06 Red-Side Autonomous Algorithm Architecture and Implementation](doc/06-red-side-algorithm-architecture.en.md) |
| Environment setup | [Installation](INSTALL.en.md) |
| Scenario execution and configuration | [01 Simulation Operation and Scenario Configuration](doc/01-simulation-operation-and-scenario-configuration.en.md) |
| Drone control and sensors | [02 Drone Control and Interfaces](doc/02-drone-control-and-interfaces.en.md) |
| Results and replay | [03 Simulation Results and Replay](doc/03-results-and-replay.en.md) |
| Map development | [04 Map Development Guide](doc/developers/04-map-development.en.md) |
| Simulation engine development | [05 System Architecture and Development Testing](doc/developers/05-system-architecture-and-development.en.md) |

## 8. Project Foundation

The red-side algorithm was developed by TeamMystery. It reuses the original general autonomous control components in `blue_reference_core.py` and extends them with red-side-specific mapping, cooperation, and simulated task mechanisms. The physics simulation foundation is derived from [Swarm-Rescue](https://github.com/emmanuel-battesti/swarm-rescue). See [LICENSE](LICENSE) for licensing terms.

## 9. Derivative Work and Citation

SwarmArena is released under the [MIT License](LICENSE). Its notice-retention condition applies to all copies or substantial portions of the software, including modified versions containing relevant code. When developing, integrating, or redistributing software based on the TeamMystery red-side algorithm, **you must retain the complete TeamMystery (dust-creat) copyright notice, including the original GitHub repository link, and the MIT permission notice**.

The project's [NOTICE](NOTICE) further explains its attribution requirements. The red-side algorithm directory also includes its own [LICENSE](src/swarm_rescue/solutions/red/LICENSE) and [NOTICE](src/swarm_rescue/solutions/red/NOTICE), and every source file contains SPDX license and copyright information. When distributing projects containing red-side code, retain this license and copyright information with the code, along with applicable upstream copyright and license notices. Please clearly acknowledge the source in the README or relevant technical documentation of published derivative projects, and use the citation format provided by this repository for papers and research reports.

The following attribution format is recommended.

```markdown
This project builds upon TeamMystery's [SwarmArena](https://github.com/dust-creat/swarm-arena),
a multi-UAV autonomous coordination and 2D simulation platform.
```

Academic papers, technical reports, and research can use the following BibTeX citation.

```bibtex
@software{swarm_arena_teammystery,
  author = {{TeamMystery}},
  title  = {SwarmArena: Multi-UAV Autonomous Coordination and Simulation Platform},
  year   = {2026},
  url    = {https://github.com/dust-creat/swarm-arena}
}
```

The repository provides a standardized [CITATION.cff](CITATION.cff) for generating software citations in GitHub and reference management tools. The original repository is [dust-creat/swarm-arena](https://github.com/dust-creat/swarm-arena).
