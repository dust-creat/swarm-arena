# Simulation Operation and Scenario Configuration

[中文](01-仿真运行与场景配置.md) | **English**

Run commands from the repository root using the Python virtual environment in which the project is installed. Use `.\.venv\Scripts\python.exe` in Windows PowerShell and `.venv/bin/python` on Linux and macOS. The examples below use Windows paths.

## 1. Task Modes

| Mode | Workflow | Main outputs |
|---|---|---|
| `place` | Explore the environment, avoid obstacles, deploy targets, and produce an obstacle map | Target layout JSON, grid map, and state recording |
| `rescue` | Load a target layout, search for targets, grasp them, and transport them to `DisposalCenter` | Target disposal progress, health, elapsed time, and state recording |

The system's target class is `Bomb`; it supports static positions and patrol paths. The `team_mode` YAML field selects the mode, and `solutions/my_drone_eval.py` returns the applicable controller. By default, deployment mode loads TeamMystery's `RedDrone` from `solutions/red/drone.py`, and transport mode loads `MyDroneRescueExample`.

## 2. Launch Built-in Scenarios

The project provides two preset YAML files for exploration and deployment, and target transport, respectively.

```powershell
# Exploration and deployment
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml

# Target transport (load an external layout JSON)
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --bombs-file path/to/bombs.json
```

Both presets use `Map10t3`. This map has no default target layout, so transport experiments require loading an existing JSON file or placing targets in interactive editing mode.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --manual-bomb-edit --manual-bombs-out layout.json
```

## 3. Graphical Interface Controls

Use the Play/Pause button in the normal simulation window to control simulation advancement. The following shortcuts are implemented by `GuiSR`.

| Shortcut | Function |
|---|---|
| `L` | Show or hide LiDAR rays |
| `S` | Show or hide semantic sensor rays |
| `P` | Show or hide GPS visualization |
| `C` | Show or hide communication visualization |
| `M` | Send a debug message from drone 0 |
| `R` | Reset the simulation playground and noise visualization state |
| `Q` | Request the end of the current round |
| `E` | Close the window and exit the program |

When `--manual-bomb-edit` is enabled, the following operations are available before starting a transport task.

| Operation | Function |
|---|---|
| Left click | Add a target at the current location |
| Right click | Remove the nearest target |
| `I` | Import a target layout JSON |
| `J` | Export a target layout JSON |
| `K` | Clear all targets |
| `Enter` | Confirm editing and release the execution lock |

You can also use a standalone tool to edit only the target layout, making it convenient to reuse the same layout repeatedly.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.tools.bomb_editor Map10t3 -o layout.json
```

## 4. Create a Custom Scenario Configuration

Create `config/local_simulation.yml` with the configuration below. This example runs one exploration and deployment round on `Map10t3`, then reuses its generated layout for transport.

```yaml
stat_saving_enabled: true
state_recording_enabled: true
video_capture_enabled: false

evaluation_plan:
  - map_name: Map10t3
    team_mode: place
    number_drones: 8
    initial_bombs_per_drone: 2
    nb_rounds: 1
    config_weight: 1
    zones_config: [NO_COM_ZONE, NO_GPS_ZONE]

  - map_name: Map10t3
    team_mode: rescue
    number_drones: 12
    bombs_file: auto
    nb_rounds: 1
    config_weight: 1
    zones_config: [NO_COM_ZONE, NO_GPS_ZONE]
```

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/local_simulation.yml
```

### Configuration Fields

| Field | Purpose |
|---|---|
| `evaluation_plan` | List of scenarios to execute in order |
| `map_name` | Python map class name, which must be imported in `launcher.py` |
| `team_mode` | `place` or `rescue`, specified at the top level or per scenario |
| `number_drones` | Override the map class's default fleet size |
| `initial_bombs_per_drone` | Initial per-drone target inventory in `place` mode |
| `bombs_file` | Target layout for `rescue`; `auto` or `last` uses the preceding deployment result from the same run |
| `nb_rounds` | Number of repetitions for the scenario, default 1 |
| `config_weight` | Weight in aggregated system metrics, default 1 |
| `zones_config` | Enable the specified types of special zones defined in the map |
| `stat_saving_enabled` | Save statistics and related outputs, default `true` |
| `state_recording_enabled` | Record simulation state, default `true` |
| `video_capture_enabled` | Capture video, default `false` |
| `time_best_ratio` | Ratio defining the full-score threshold for target transport time, default 0.3 |

`number_drones`, `initial_bombs_per_drone`, and `bombs_file` also support top-level defaults. Later scenarios can override these values. `auto` and `last` depend on a layout generated earlier in the same program run; use the layout file path for separate runs.

### Maps and Execution Duration

The launcher currently registers `Map01` through `Map09`, `Map07t4`, and `Map10t3`. See `src/swarm_rescue/maps/` for map code and `map_data/` for available map source files.

The built-in parameters for `Map10t3` are as follows.

| Parameter | Current value |
|---|---:|
| Map dimensions | 1800 × 1200 px |
| Simulation step limit | 5400 steps |
| Actual runtime limit | 180 s |
| Fleet size in the preset exploration and deployment scenario | 8 |
| Inventory per drone in the preset exploration and deployment scenario | 2 |
| Fleet size in the preset transport scenario | 12 |
| Repetitions per preset configuration | 2 |

The map class defines the step and wall-clock limits through `_max_timestep_limit` and `_max_walltime_limit`. Simulation time follows the number of physics steps, while actual runtime depends on computation speed.

### Special Zones

| Configuration name | Simulation effect |
|---|---|
| `NO_COM_ZONE` | Drone communication is disabled |
| `NO_GPS_ZONE` | GPS and compass are unavailable |
| `KILL_ZONE` | Device-disabling zone supported by the engine; the effect depends on whether the map defines the corresponding entity |

`zones_config: []` leaves the corresponding zone types inactive. The map must define a zone for its configuration to take effect. See the [Map Development Guide](developers/04-map-development.en.md) for creating custom zones.

## 5. Target Layout Files

The layout JSON records the map name, zone configuration, and target coordinates. The coordinates use the world coordinate system with the map center as its origin. The example below demonstrates the data format. Before using a layout, verify in the map editor that its positions are traversable.

```json
{
  "map_name": "Map10t3",
  "zones_config": ["NO_COM_ZONE", "NO_GPS_ZONE"],
  "bombs": [
    {"x": 50, "y": 100, "theta": 0},
    {"x": 100, "y": 150, "theta": 0, "path": [[100, 150], [140, 150]]}
  ]
}
```

`path` is an optional sequence of world-coordinate points for a dynamic target. Omit `path` for a static target. Actual movement in the engine depends on the path, collisions, and grasping state.

## 6. Launcher Arguments

| Argument | Function |
|---|---|
| `-c` / `--config` | Select a YAML scenario configuration |
| `--headless` / `-H` | Run the simulation headlessly |
| `--team place` or `--team rescue` | Set the default task mode; an explicit scenario-level `team_mode` takes precedence |
| `--bombs-file` | Set a default layout file; the scenario configuration takes precedence if it already specifies `bombs_file` |
| `--manual-bomb-edit` | Start interactive layout editing in transport mode |
| `--manual-bombs-in` | Import file for editing mode |
| `--manual-bombs-out` | Export file for editing mode |
| `--competition` | Sensor-only controller mode, restricting access to ground-truth APIs in `control()` for autonomous navigation validation |
| `--stop_at_first_crash` / `-s` | Stop at the first exception |
| `--hide_solution_output` / `-o` | Hide controller print output |
| `--replay` | Replay an existing `.npz` state file |

## 7. Batch Execution

Configure `nb_rounds` and multiple `evaluation_plan` scenarios to run experiments sequentially. Headless mode is suitable for runs that do not require interactive input.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher --headless -c config/local_simulation.yml
```

On a Linux server without a display, use the following command.

```bash
xvfb-run -a -s "-screen 0 1920x1080x24" .venv/bin/python -m swarm_rescue.launcher --headless -c config/local_simulation.yml
```

A deployment scenario ends at its step or runtime limit, or when the grid map is submitted. A transport scenario ends early after all targets in a nonempty target set are disposed of, subject to the same step and wall-clock limits. See [Simulation Results and Replay](03-results-and-replay.en.md) for simulation outputs and replay.
