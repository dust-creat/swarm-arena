# System Architecture and Development Testing

[中文](05-系统架构与开发测试.md) | **English**

This guide introduces SwarmArena's simulation and experimentation platform and its extension entry points. The platform provides common scenario, observation, communication, physical control, and recording interfaces for the red-side autonomous algorithm. The project uses a `src` layout; after editable installation, changes to the source become available to the running environment. See [Red-Side Autonomous Algorithm Architecture and Implementation](../06-red-side-algorithm-architecture.en.md) for the algorithm's technical architecture, implementation principles, and module responsibilities.

## 1. System Modules and Data Flow

```mermaid
flowchart TD
    A[Scenario YAML] --> B[Launcher]
    C[Map and target layout] --> B
    D[Controller entry point] --> B
    B --> E[MapAbstract and Playground]
    E --> F[Drone sensors and communication]
    F --> G[DroneAbstract controller]
    G --> H[Actuators and physics engine]
    H --> E
    E --> I[GuiSR / headless operation]
    I --> J[State recording and result analysis]
```

| Module | Responsibility |
|---|---|
| `launcher.py` | Parse launch arguments, load scenarios, create maps and controllers, manage simulation rounds and outputs |
| `entry_point.py` | Resolve the controller entry point and return the concrete drone class |
| `solutions/` | Autonomous controllers, navigation, task decisions, and swarm cooperation |
| `maps/` | Map dimensions, walls, spawn positions, targets, special zones, and time limits |
| `simulation/drone/` | Drone base classes, motion control, communication, grasping, deployment, and device implementation |
| `simulation/ray_sensors/` | LiDAR and semantic sensors, and CPU/GPU ray computation |
| `simulation/elements/` | Environmental entities such as walls, targets, disposal centers, and denied zones |
| `simulation/gui_map/` | Playground, physics advancement, GUI, collision handling, and state replay |
| `simulation/utils/` | Coordinates, poses, time, noise, and system constants |
| `simulation/reporting/` | Scenario configuration, state recording, metrics, layout I/O, and report generation |
| `tools/` | Map editing, format conversion, target editing, visualization, and environment information checks |

### 1.1 Simulation Execution Lifecycle

```mermaid
sequenceDiagram
    participant U as Scenario configuration
    participant L as Launcher
    participant M as MapAbstract / Playground
    participant R as RedDrone and other controllers
    participant G as GuiSR
    participant O as Recording and analysis
    U->>L: Read YAML and mode parameters
    L->>M: Create map and drone instances
    L->>G: Initialize graphical or headless execution
    loop Every simulation step
        G->>R: Collect broadcast messages
        G->>R: Call control and collect actions
        G->>M: Apply all drone actions
        M->>M: Physics substeps and collision handling
        M->>M: Compute observations and transmit messages
        G->>O: Save current state
    end
    G->>O: End round and produce results
```

1. `Launcher` loads the scenario list and selects a controller class through `entry_point.py`. Derived maps of `MapAbstract` construct environmental entities and drone instances and pass public configurations such as map dimensions, fleet size, task mode, and execution limits to controllers through `MiscData`.
2. `GuiSR.on_update()` filters drones that are still active based on their survival state and collects outgoing messages and action dictionaries from their controllers. The red-side `RedDrone` sensor snapshot and algorithm updates occur at this stage.
3. `Playground.step()` first executes `pre_step()` and device commands, advances Pymunk physics substeps and processes collisions, calculates sensor observations, executes `post_step()`, and then distributes the round's messages through communicators.
4. In the next frame the controller reads the updated state and messages it actually received, confirming the previous frame's action results and completing the perception, decision, execution, and feedback loop.
5. When the step or wall-clock limit, a task termination condition, or an authorized map submission is reached, the platform completes state recording, file saving, and resource cleanup before advancing to the next scenario or round.

### 1.2 Device and Actuator Simulation

Perception is implemented in `simulation/drone/drone_sensors.py` and `simulation/ray_sensors/`, supporting noisy absolute localization, relative odometry, and ray observations. The CPU/GPU paths in `ray_compute.py` provide the algorithm with a unified representation of LiDAR and semantic sensor results. Zone entities such as `NoGpsZone` and `NoComZone` change observation and communication availability by enabling or disabling devices.

Actuators are implemented in `simulation/drone/controller.py`, `drone_base.py`, `grasper.py`, and `bomb_deployer.py`, responsible respectively for normalized control inputs, physical motion, grasping, and virtual deployment. Pymunk calculates collisions between walls, drones, and other entities. The simulator maintains health values, entity states, and task counters according to configuration. The estimated maps and plans used internally by the red-side controller are independent of the platform's ground-truth geometry and physics state.

### 1.3 Scenario and Results Management

`simulation/reporting/evaluation.py` provides `EvalPlan`, `EvalConfig`, and zone configuration parsing. `launcher.py` manages the `place` and `rescue` modes, map instances, target layout I/O, and multi-round execution. The map tools can generate map classes and wall modules from existing JSON/PNG files and independently edit simulated targets.

`StateRecorder` saves simulation state and scenario metadata, and the replay script uses map classes to restore environmental geometry. `bombs_io.py` saves target layouts, grid outputs, and map analysis images. `DataSaver` and evaluation modules handle statistics and report data. Red-side developers can reproduce experiments using the same map and configuration and inspect localization, cooperation, routes, and task execution results through state recordings.

## 2. Simulation Parameters and Maps

Current common system parameters are defined in `simulation/utils/constants.py`.

| Parameter | Current default |
|---|---:|
| `FRAME_RATE` (simulation physics step) | 1/30 s |
| `LINEAR_SPEED_RATIO` | 3.0 |
| `ANGULAR_SPEED_RATIO` | 0.6 |
| `LINEAR_SPEED_RATIO_BOMB` | 1.0 |
| `DRONE_INITIAL_HEALTH` | 25 |
| `COLLISION_COOLDOWN_SECONDS` | 1.0 s |
| `RESOLUTION_LIDAR_SENSOR` | 181 |
| `MAX_RANGE_LIDAR_SENSOR` | 200 px |
| `RESOLUTION_SEMANTIC_SENSOR` | 35 |
| `MAX_RANGE_SEMANTIC_SENSOR` | 100 px |
| `RANGE_COMMUNICATION` | 150 px |

Scenario-specific map dimensions, spawn distributions, target paths, obstacles, zones, and time limits are defined by the corresponding map classes in `maps/`. YAML can override the number of drones and enable different zone configurations. See the [Map Development Guide](04-map-development.en.md) for creating and registering maps.

## 3. Development Entry Points

### Extending Controllers

1. Create a controller derived from `DroneAbstract` in `solutions/`.
2. Implement perception, communication, control, and internal state logic.
3. Register the controller in `my_drone_eval.py`.
4. Create a local YAML configuration, run a single visualized round, and validate the behavior before batch experiments.

See [Drone Control and Interfaces](../02-drone-control-and-interfaces.en.md) for specific method names, return values, and control dictionaries.

### Extending the Simulation Environment

When adding entities, refer to existing classes in `simulation/elements/` and handle physics properties, collision types, sensor visibility, initialization, and cleanup as needed.

When adding sensors, refer to `simulation/drone/drone_sensors.py` or `simulation/ray_sensors/`. Consider noise, device states, sampling timing, and display behavior. GPU and CPU ray computation must maintain consistent input and output conventions.

When adding control actions, refer to `simulation/drone/controller.py` and device implementations, and check the interfaces between action dictionaries, controllers, and physics advancement. When adding scenario configuration fields, update parsing and execution in both `simulation/reporting/evaluation.py` and `launcher.py`.

### Extending Recording and Replay

State data structures and reading logic are in `simulation/reporting/state_recorder.py` and `state_replayer.py`; visualization logic is in `simulation/gui_map/replay_view.py`. When extending entity or sensor recording fields, check behavior when reading older state files.

## 4. Debugging Tools

| Command or file | Purpose |
|---|---|
| `python -m swarm_rescue.tools.opengl_info` | Inspect the graphics environment |
| `python -m swarm_rescue.tools.map_wall_editor` | Visually edit maps |
| `python -m swarm_rescue.tools.bomb_editor Map10t3` | Edit target layouts |
| `examples/example_keyboard.py` | Keyboard control example |
| `examples/example_display_lidar.py` | LiDAR visualization example |
| `examples/example_pid_rotation.py` | Rotation control example |
| `examples/example_mapping.py` | Environment mapping example |
| `examples/example_disablers.py` | Device-denied zone example |
| `examples/example_moving_bomb.py` | Dynamic target example |

In the table above, `python` refers to the virtual environment interpreter with the project installed. Use `GuiSR` sensor visualization options and GUI keyboard shortcuts to compare measurements and motion behavior.

## 5. Automated Testing

Run the following commands from the project root. The Windows examples use the virtual environment's interpreter.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Tests for specific modules can be run separately.

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_bombs_io.py tests/test_eval_plan_number_drones.py
.\.venv\Scripts\python.exe -m pytest tests/test_drone_distance_sensors.py tests/test_semantic_sensor_noise.py
```

Existing tests cover map conversion, device noise, ray computation, target I/O, grasping and disposal counts, collision cooldowns, drone destruction, timing statistics, state recording, map analysis, and coverage analysis.

Tests involving windows or graphics contexts require an available OpenGL environment. On a headless Linux host, use `xvfb-run -a .venv/bin/python -m pytest`.

## 6. System Validation Workflow

When changing core simulation logic, validate it in the following order.

1. Check relevant parameters, device interfaces, and data formats.
2. Run the corresponding module's automated tests.
3. Complete a graphical simulation round on a simple map, observing motion, sensors, collisions, and target interaction.
4. Validate device outages and recovery behavior in GPS-denied or communication-denied zones.
5. Run repeated headless simulations, then replay the recordings to compare task execution and results.

Extensions for scenarios and control algorithms use the same launcher. See [Simulation Operation and Scenario Configuration](../01-simulation-operation-and-scenario-configuration.en.md) for operational examples.
