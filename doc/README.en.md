# SwarmArena Project Documentation

[中文](README.md) | **English**

SwarmArena consists of a multi-UAV red-side autonomous algorithm framework and a 2D simulation and experimentation platform. The documentation introduces the core algorithms and their implementations first, followed by the support the platform provides for research and development, scenario configuration, visualization, and evaluation.

## Core Algorithms

| Document | Main contents |
|---|---|
| **[06 Red-Side Autonomous Algorithm Architecture and Implementation](06-red-side-algorithm-architecture.en.md)** | System layers, sensor fusion, EKF, graph-based SLAM, dual maps, map fusion, frontier exploration, D* Lite/JPS-X, distributed tasks, and an index of all 44 source modules |
| [02 Drone Control and Interfaces](02-drone-control-and-interfaces.en.md) | Controllers, perception, communication, actuators, and public task interfaces |

## Simulation Platform Operation

| Document | Main contents |
|---|---|
| [Installation and Environment Setup](../INSTALL.en.md) | Python, OpenGL, virtual environments, and troubleshooting |
| [01 Simulation Operation and Scenario Configuration](01-simulation-operation-and-scenario-configuration.en.md) | Starting the simulator, task modes, scenario configuration, GUI operation, and batch execution |
| [03 Simulation Results and Replay](03-results-and-replay.en.md) | Output directories, state recording, result inspection, replay, and analysis |

## Simulation Platform Development

| Document | Main contents |
|---|---|
| [04 Map Development Guide](developers/04-map-development.en.md) | PNG/JSON map conversion, editing, map classes, and target layouts |
| [05 System Architecture and Development Testing](developers/05-system-architecture-and-development.en.md) | Platform lifecycle, core modules, controller integration, simulation extensions, testing, and debugging |

Start with [Red-Side Autonomous Algorithm Architecture and Implementation](06-red-side-algorithm-architecture.en.md), then install the environment and run the default simulation. Consult the controller interfaces and source code index when modifying algorithms. Refer to the platform architecture, map development guide, and result analysis guide when extending experimental environments.

When copying, modifying, or distributing copies or substantial portions of the red-side algorithm, you must retain the complete TeamMystery (dust-creat) copyright notice, original repository link, and permission notice under the [MIT License](../LICENSE). Citation formats are provided in [Derivative Work and Citation](../README.en.md#9-derivative-work-and-citation) and [CITATION.cff](../CITATION.cff).
