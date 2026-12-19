# Simulation Results and Replay

[中文](03-仿真结果与回放.md) | **English**

The system supports state recording, live logs, target layout saving, mapping comparisons, and statistical files. Enable the required outputs in YAML according to the experiment's objectives.

## 1. Output Switches

```yaml
stat_saving_enabled: true
state_recording_enabled: true
video_capture_enabled: false
```

| Switch | Description |
|---|---|
| `stat_saving_enabled` | Save simulation statistics, images, and corresponding run reports |
| `state_recording_enabled` | Save `.npz` state recordings for each round for later replay |
| `video_capture_enabled` | Save video of the simulation, which may increase runtime |

Exploration and deployment mode additionally outputs the round's target layout and related visualizations. Layout files can still be generated when statistics saving is disabled. Grid map output requires the controller to call `submit_exploration_map()`.

## 2. Output Directory

The default output directory is `results_swarm_rescue/` in the repository root.

```text
results_swarm_rescue/
└── teamNNN_timestamp/
    ├── recordings/            # State recording .npz files (when enabled)
    ├── *_bombs.json            # Target deployment layout
    ├── *_exploration.json      # Grid map produced by the controller
    ├── *_exploration_diff.png  # Wall map comparison
    ├── *_wall_destruction.png  # Simulated target wall-coverage analysis
    └── ...                     # Statistics CSV, screenshots, video, and related outputs
```

Output names include the map, round, zone configuration, and run identifier. The specific directories and files depend on task mode and output switches.

An environment variable can specify the output directory. Run the following example in Windows PowerShell.

```powershell
$env:SWARM_RESCUE_RESULTS_DIR = Join-Path (Get-Location).Path 'results_swarm_rescue'
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml
```

`SWARM_RESCUE_RESULT_PATH` can specify the exact directory for the current run. It takes precedence over `SWARM_RESCUE_RESULTS_DIR`. The path logic is in `simulation/reporting/result_path_creator.py`.

## 3. State Recording and Replay

After enabling `state_recording_enabled`, the system saves each round's state as compressed NumPy data. It records the positions, headings, and states of drones and targets, as well as the map name, zone configuration, and other information needed for replay.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher --replay 'path/to/recording.npz'
```

The replay window supports the following shortcuts.

| Shortcut | Function |
|---|---|
| `Space` | Play or pause |
| `Left` / `Right` | Previous frame / next frame |
| `Up` / `Down` | Increase or decrease playback speed |
| `Home` / `End` | Jump to the first or last frame |
| `Q` / `Esc` | Exit replay |

Replay reconstructs the scenario from information such as the recorded map name and zone configuration. When an older recording lacks zone configuration, the corresponding denied zones will not be reconstructed. Replay uses a GUI and requires an available graphics environment.

## 4. Video

With `video_capture_enabled: true`, the simulator can generate AVI video. The `VIDEO_RECORDING_SCALE` environment variable controls the recording resolution ratio, which defaults to 0.5. Video encoding and image readback consume computation resources, so state files can be prioritized for long-running or repeated experiments.

## 5. Simulation Statistics

At the end of each round, the launcher reports task progress, runtime, and health statistics. Common metrics are listed below.

| Metric | Description |
|---|---|
| `elapsed_timestep` | Number of simulation steps actually advanced |
| `elapsed_walltime` | Actual runtime in seconds |
| `full_disposal_timestep` | Simulation step when all targets were disposed of |
| `disposed_number` | Number of targets disposed of |
| `placed_bomb_count` | Number of retained targets deployed at the end |
| `remaining_inventory` | Remaining deployment inventory |
| `mean_drones_health` | Average remaining drone health |
| `percent_drones_destroyed` | Fraction of drones lost |
| `score_exploration` | Trajectory exploration metric recorded by the simulator |
| `score_health_returned` | Normalized health in the map's return area, or across the entire area when there is no return zone |

Interpret elapsed time in combination with the scenario's simulation step and actual runtime limits. When the actual runtime limit is reached, the simulation may not have completed the configured number of steps.

The built-in metric implementation is in `simulation/reporting/score_manager.py`, `place_score_manager.py`, and `time_score.py`. In local deployment experiments the target layout difficulty field may show `pending`, indicating a lack of external reference transport-run data. Other metrics and the original target layout can still be analyzed.

## 6. Map Quality Analysis

The `*_exploration.json` generated by calling `submit_exploration_map(grid)` stores the actual output grid. `*_exploration_diff.png` displays ground-truth walls, the output map, and pixel-level contributions side by side to diagnose positional errors, missed detections, or false detections.

| Comparison image color | Meaning |
|---|---|
| Green | Wall hit |
| Blue-gray | Missed ground-truth wall surface counted in the analysis |
| Gray | Deep wall interior and other pixels excluded under the current weights |
| Amber | Prediction within the allowable error range |
| Red | Prediction far from ground-truth walls; intensity represents error contribution |

The map analyzer is located in `tools/map_exploration_scoring.py`. The current default configuration primarily evaluates wall surfaces. Extra obstacle pixels within 10 px of a ground-truth wall lie in the no-penalty zone; more distant false detections contribute to the error term. The ground-truth wall grid is constructed from entities, while disposal centers, return zones, and sensor-denied zones retain their own categories and are excluded from walls.

## 7. Deployment Coverage Analysis

`*_wall_destruction.png` computes the union of covered walls from actual simulated target locations and the configured analysis radius, displaying covered interior and boundary walls as well as uncovered areas. This is useful for evaluating how different target layouts cover simulated environment geometry.

The default coverage radius is 12% of the shorter map dimension, and the boundary wall weight is 0.5. For `Map10t3`, the corresponding radius is 144 px. The coverage calculation is implemented in `simulation/reporting/place_score_manager.py` and handled separately from target grasping, transport, and collisions in interactive scenarios.

## 8. Reusing Results

Find `*_bombs.json` in a deployment run's output directory and pass it to a transport scenario on the same map. This enables different controllers to run on the same target layout.

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_rescue_eval_plan.yml --bombs-file 'path/to/Map10t3_rd01_bombs.json'
```

Save the scenario YAML, controller version, map version, layout JSON, and `.npz` state file together to reproduce experimental conditions and diagnose problems.
