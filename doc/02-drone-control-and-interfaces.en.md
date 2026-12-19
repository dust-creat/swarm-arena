# Drone Control and Interfaces

[中文](02-无人机控制与接口.md) | **English**

The system uses a discrete simulation loop of perception, communication, control, and physics updates. Controllers obtain observations through the device interfaces of `DroneAbstract` and compute motion and task actions. Each drone instance maintains its own internal state. See [Red-Side Autonomous Algorithm Architecture and Implementation](06-red-side-algorithm-architecture.en.md) for how SwarmArena's red-side algorithm organizes these interfaces.

## 1. Custom Controllers

Create `my_controller.py` in `src/swarm_rescue/solutions/`.

```python
from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.controller import CommandsDict


class MyController(DroneAbstract):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.steps = 0

    def define_message_for_all(self):
        pos = self.measured_gps_position()
        return {"id": self.identifier, "pos": pos.tolist() if pos is not None else None}

    def control(self) -> CommandsDict:
        self.steps += 1
        return {"forward": 0.0, "lateral": 0.0, "rotation": 0.0, "grasper": 0}
```

Import the corresponding class in `solutions/my_drone_eval.py` and use the entry function to return the class object according to the task mode.

```python
from swarm_rescue.solutions.my_controller import MyController


def drone_class_for_mode(mode: str):
    return MyController
```

If both modes share the same controller, you can also define a `MyDroneEval` class in `my_drone_eval.py`. The entry-point loader prioritizes `drone_class_for_mode()` and uses `MyDroneEval` when the factory function is absent.

Deployment and transport modes can register different controllers. The constructor accepts simulator-provided parameters, including `identifier` and `misc_data`, and must pass them to the base class. `define_message_for_all()` and `control()` are the two fundamental methods a controller implements.

The default deployment controller is TeamMystery's `RedDrone` in `red/drone.py`. Its `red/` package contains the modules for graph-based SLAM, navigation, map fusion, distributed task coordination, and deployment execution. The basic `my_drone_place_example.py` demonstrates cruising, obstacle avoidance, inventory broadcasting, and map output. `my_drone_rescue_example.py` demonstrates state transitions for target search, tracking, grasping, transport, and release.

## 2. World Coordinates and Motion Directions

- The map center is `(0, 0)`, with positive x to the right and positive y upward. Distances are measured in world pixels.
- Heading is expressed in radians, typically in `[-π, π]`, with counterclockwise rotation positive and zero pointing along positive x.
- The image-coordinate origin is in the upper-left corner, with the y direction reversed relative to world coordinates.
- Sensor ray angles are relative to the drone's heading.

## 3. Perception Interfaces

Sensors may be noisy, and measurement methods may return `None` when a device is disabled. Algorithms should check returned values and device status.

### GPS and Compass

| Method | Return value or function |
|---|---|
| `measured_gps_position()` | Measured position `[x, y]`, or `None` |
| `gps_values()` | Raw GPS measurement data |
| `gps_is_disabled()` | Whether GPS is disabled |
| `measured_compass_angle()` | Measured heading, or `None` |
| `compass_values()` | Raw compass data |
| `compass_is_disabled()` | Whether the compass is disabled |

GPS and compass observations contain temporally correlated noise. When absolute localization is unavailable, odometry can be used for relative motion estimation.

### Odometry

| Method | Return value or function |
|---|---|
| `odometer_values()` | `[dist_travel, alpha, theta]`, or `None` |
| `measured_velocity()` | Measured velocity `[vx, vy]`, or `None` |
| `measured_angular_velocity()` | Measured angular velocity, or `None` |
| `odometer_is_disabled()` | Whether odometry is disabled |

Here, `dist_travel` is the single-step displacement, `alpha` is its angle relative to the previous frame's heading, and `theta` is the single-step heading change.

### LiDAR

| Method | Return value or function |
|---|---|
| `lidar_values()` | Range measurements for 181 rays, or `None` |
| `lidar_rays_angles()` | Ray angles aligned with the distance array |
| `lidar_is_disabled()` | Whether LiDAR is disabled |

The current implementation has a 360° field of view and a maximum range of 200 px. Distance measurements contain Gaussian noise and can be used for obstacle identification, local navigation, and grid mapping.

```python
import numpy as np

distances = self.lidar_values()
if distances is not None:
    angles = self.lidar_rays_angles()
    front = np.abs(angles) < np.pi / 9
    front_clearance = np.min(distances[front])
```

### Semantic Sensor

The current implementation has 35 rays, a 360° field of view, and a maximum range of 100 px. `semantic_values()` returns a list of detection records or `None`; `semantic_is_disabled()` checks device status.

| Detection field | Meaning |
|---|---|
| `distance` | Distance to the entity |
| `angle` | Detection angle relative to the drone heading |
| `entity_type` | Entity type enumeration |
| `grasped` | Whether the target has been grasped |

Entity types include `BOMB`, `DISPOSAL_CENTER`, `DRONE`, and `OTHER`. Wall observations should be handled through LiDAR.

```python
from swarm_rescue.simulation.ray_sensors.drone_semantic_sensor import DroneSemanticSensor

for hit in self.semantic_values() or []:
    if hit.entity_type == DroneSemanticSensor.TypeEntity.BOMB and not hit.grasped:
        target_distance = hit.distance
        target_angle = hit.angle
```

Constants for range, resolution, initial health, and communication radius are centralized in `simulation/utils/constants.py`.

## 4. Communication Interfaces

`define_message_for_all()` returns the Python object to broadcast. The current communication radius is 150 px. At each simulation step, incoming messages can be read from `self.communicator.received_messages`. Each entry consists of the sender's communicator and the message object.

```python
def define_message_for_all(self):
    return {"id": self.identifier, "inventory": self.carried_bombs_count()}


def read_messages(self):
    for _, message in self.communicator.received_messages:
        if isinstance(message, dict) and "id" in message:
            sender = message["id"]
```

Communication is disabled after entering a communication-denied zone; check this using `communicator_is_disabled()`. Controllers can implement message caching, expiration times, and synchronization after reconnection for collaboration across regions.

## 5. Actuators

`control()` returns a `CommandsDict` at each step.

| Field | Values | Function |
|---|---|---|
| `forward` | `[-1, 1]` | Forward thrust |
| `lateral` | `[-1, 1]` | Lateral thrust |
| `rotation` | `[-1, 1]` | Rotation control, positive counterclockwise |
| `grasper` | `0` or `1` | Release or enable the grasper |
| `place_bomb` | `0` or `1` | Deploy a simulated target, enabled only in `place` mode |

### Grasping and Transport

Use the semantic sensor to locate the target, adjust the heading, and approach it. With `grasper=1`, a grasp is established upon valid contact between the grasper and the target. `grasped_bombs()` returns the list of currently grasped targets. Transport the grasped target to its disposal center, where the simulator handles disposal. Set `grasper=0` to release it actively.

### Target Deployment

A rising edge of `place_bomb` from `0 → 1` triggers a single deployment. Continuously returning 1 does not trigger repeated deployments. `carried_bombs_count()` returns the remaining inventory.

The following example attempts a simulated deployment every 60 steps.

```python
cmd = {"forward": 0.5, "lateral": 0.0, "rotation": 0.0, "grasper": 0, "place_bomb": 0}
if self.steps % 60 == 0 and self.carried_bombs_count() > 0:
    cmd["place_bomb"] = 1
```

Deployment may fail due to depleted inventory, an active grasper, insufficient spacing from an existing target (24 px), or overlap with the disposal center. Confirm the action result through inventory changes or environmental observations.

## 6. Environment Mapping Interface

`submit_exploration_map(grid)` accepts a two-dimensional NumPy array of shape `(H, W)`. `self.size_area` returns `(W, H)`, nonzero values represent obstacles, and zero represents free space. Convert world coordinates to image indices using the following expressions.

```python
col = round(x + W / 2)
row = round(-y + H / 2)
```

A typical mapping process projects LiDAR measurement endpoints from local to world coordinates, accumulates observations to estimate wall geometry, and produces a grid with 1 px resolution.

```python
import numpy as np

width, height = self.size_area
grid = np.zeros((height, width), dtype=np.uint8)
# Populate grid with the confirmed obstacle pixels.
self.submit_exploration_map(grid)
```

This call ends the current deployment round. A multi-drone system therefore needs to aggregate observations first, then have a selected coordinating controller output the final map. See [Simulation Results and Replay](03-results-and-replay.en.md) for map evaluation and comparison images.

## 7. State Interfaces and Physics Parameters

| Interface | Meaning |
|---|---|
| `identifier` | Unique instance identifier |
| `size_area` | Scenario dimensions |
| `drone_health` | Current health; initial value 25 |
| `elapsed_timestep` | Number of simulation steps elapsed |
| `elapsed_walltime` | Actual elapsed time |
| `is_inside_return_area` | Whether the drone is inside the map's return area |

The current simulation step is `1 / 30` seconds of simulated time. The collision damage cooldown interval is 1 simulated second. A drone is removed when its health reaches zero.

## 8. Ground Truth and Sensor Debugging

The system's `true_position()`, `true_angle()`, `true_velocity()`, and `true_angular_velocity()` methods provide simulated ground truth for local debugging and comparison with sensor estimates.

Enabling `--competition` during autonomous-control reliability experiments restricts ground-truth interfaces within `control()`. Controllers need to use measurements, odometry, and other available observations for autonomous decisions. Direct access to `self.position`, `self.angle`, `self.velocity`, or `self.angular_velocity` is restricted by the base class.

## 9. Standalone Examples

`examples/` contains scripts such as `example_display_lidar.py`, `example_semantic_sensor.py`, `example_mapping.py`, `example_pid_rotation.py`, `example_pid_translation.py`, `example_gps_disablers.py`, `example_com_disabler.py`, and `example_moving_bomb.py`. Run them individually from the project root using the virtual environment's Python to observe the corresponding sensor, control, and environment features in isolation.
