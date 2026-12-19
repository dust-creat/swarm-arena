# Map Development Guide

[中文](04-地图开发指南.md) | **English**

This document describes the map creation toolchain, map file specifications, target layouts, and scenario validation for the multi-UAV simulation system.

The commands below use the Linux virtual environment path `.venv/bin/python`. In Windows PowerShell, replace it with `.\.venv\Scripts\python.exe` and combine multi-line commands into one line or use PowerShell's line continuation character.

## Contents

1. [Map Creation Toolchain Overview](#1-map-creation-toolchain-overview)
2. [Extracting Walls from PNG with png_to_json](#2-extracting-walls-from-png-with-png_to_json)
3. [Converting Existing Wall Code with walls_to_json](#3-converting-existing-wall-code-with-walls_to_json)
4. [Using the Graphical Map Editor](#4-using-the-graphical-map-editor)
5. [Converting JSON to Map Code with json_to_map](#5-converting-json-to-map-code-with-json_to_map)
6. [Writing Map Classes by Hand](#6-writing-map-classes-by-hand)
7. [Map Registration](#7-map-registration)
8. [zones_config and Device-Denied Zones](#8-zones_config-and-device-denied-zones)
9. [Simulated Targets and the Bomb Editor](#9-simulated-targets-and-the-bomb-editor)
10. [Running and Validating New Maps](#10-running-and-validating-new-maps)
11. [Tool and File Reference](#11-tool-and-file-reference)

---

## 1. Map Creation Toolchain Overview

Four scripts form the map creation pipeline.

```text
Step 0 (optional)     Step 1 (optional)       Step 2                Step 3
png_to_json.py   or   walls_to_json.py   →   map_wall_editor.py →  json_to_map.py
PNG → JSON            walls_xxx.py → JSON    Visual JSON editing   JSON → map code
```

| Step | Tool | Input | Output |
|---|---|---|---|
| 0 (optional) | `png_to_json.py` | Black-and-white PNG map | Editor JSON (walls) |
| 1 (optional) | `walls_to_json.py` | Existing `walls_xxx.py` | Editor JSON (walls) |
| 2 | `map_wall_editor.py` | Editor JSON | Edited editor JSON |
| 3 | `json_to_map.py` | Editor JSON | `map_<name>.py` + `walls_<name>.py` |

The editor is the central part of the pipeline. Imported walls are first converted to **editor JSON**, then visually added, removed, or modified in the GUI. Finally, `json_to_map.py` generates runnable map code.

All tools are in `src/swarm_rescue/tools/` and use the dependencies declared by the project. The map editor prefers PySide6 and falls back to Tkinter when PySide6 is unavailable.

---

## 2. Extracting Walls from PNG with png_to_json

Vectorize a hand-drawn or reference PNG map (**black = walls, white = background**) to produce JSON recognized by the editor.

```bash
.venv/bin/python -m swarm_rescue.tools.png_to_json <input_PNG> <output_JSON> [--export-png]
```

| Parameter | Required | Description |
|---|---|---|
| `input_png` | Yes | Input PNG path |
| `output_json` | Yes | Output JSON path in editor format |
| `--export-png` | No | Also export a rendered PNG of the detection results with the same base name and directory as the output JSON |

The algorithm has two stages.

- **Solid rectangular blocks** → `rect_wall`, identified using connected-component rectangularity and thickness.
- **Linear walls** → `line_wall`, using skeletonization and the probabilistic Hough transform `HoughLinesP`.

The output JSON can be loaded directly into the editor for refinement. Vectorization has limited accuracy, so **inspect and correct the results in the editor after importing**. Common problems include interrupted corner segments, narrow strips incorrectly detected as rectangles, and text or annotations detected as walls. Clear PNGs with consistent line thickness and high contrast work best.

---

## 3. Converting Existing Wall Code with walls_to_json

Convert an existing `walls_xxx.py` (Python wall definitions) to editor JSON for further editing.

```bash
.venv/bin/python -m swarm_rescue.tools.walls_to_json <walls_file> <output_JSON> [--width width] [--height height]
```

| Parameter | Required | Description |
|---|---|---|
| `walls_file` | Yes | Path to `walls_xxx.py`, e.g. `src/swarm_rescue/maps/walls_04.py` |
| `output_JSON` | Yes | Output JSON path |
| `--width` | No | Map width (pixels), default 1113 |
| `--height` | No | Map height (pixels), default 750 |

> **Important:** `--width` and `--height` must match `self._size_area` in the corresponding `map_xxx.py`, otherwise coordinates will be misaligned.

Conversion uses **static AST parsing**, requiring neither module import nor runtime libraries.

| Source file type | JSON type |
|---|---|
| `NormalWall` | `line_wall` |
| `NormalBox` | `rect_wall` |

World coordinates are converted into canvas pixel coordinates with the y axis reversed. Expressions that cannot be evaluated statically (such as variable or function-call coordinates) are counted as skipped and reported in the terminal. Add them manually in the editor.

Example:

```bash
# The map associated with walls_04.py has dimensions 1660×1122.
.venv/bin/python -m swarm_rescue.tools.walls_to_json \
    src/swarm_rescue/maps/walls_04.py \
    /tmp/medium_edited.json \
    --width 1660 --height 1122
```

Example output, translated from the tool's Chinese log:

```
Conversion complete!
  Input: src/swarm_rescue/maps/walls_04.py
  Output: /tmp/medium_edited.json
  Map size: 1660 x 1122
  Line walls: 68
  Rectangular walls: 3
  Total elements: 71
```

---

## 4. Using the Graphical Map Editor

### 4.1 Launch

```bash
.venv/bin/python -m swarm_rescue.tools.map_wall_editor
```

The editor prefers **PySide6** (Qt) and automatically falls back to **Tkinter** if PySide6 is not installed. Both versions support the same features. The editor works with JSON maps, which can be rendered and exported as PNG for viewing.

### 4.2 Interface Layout

- **First-row toolbar** — tools (single selection), file operations, and canvas dimensions.
- **Second-row properties panel** — coordinate inputs for the selected element.
- **Status bar** — real-time information on the active tool and operation results.
- **Canvas** — white background with dashed-line previews.

### 4.3 Tools and File Operations

| Tool/button (English meaning) | Description |
|---|---|
| **Select** (`选择`) | Left-click an element to select it; right-click a wall to delete it (8 px hit tolerance for line walls). Zones cover large areas, so walls within them take selection priority. Click blank space inside a zone to select that zone |
| **Line Wall (6 px)** (`线段墙`) | Click two points to draw a 6 px-wide line wall |
| **Rectangular Wall** (`矩形墙`) | Click two diagonal corners to draw a solid rectangular wall |
| **Start Area** (`起点区域`) | Mark the drone spawn area (one globally unique area, replaced when redrawn). Only its center coordinates are used; no physical zone object is generated |
| **DisposalCenter** | Mark the target disposal center (globally unique, replaced when redrawn) |
| **NoComZone** | Mark communication-denied zones (multiple pixel rectangles supported) |
| **NoGpsZone** | Mark GPS-denied zones (multiple pixel rectangles supported) |
| **Save JSON** (`保存 JSON`) | Export the current canvas as editor JSON |
| **Load JSON** (`加载 JSON`) | Load JSON; the canvas and window adapt to the dimensions recorded in the JSON |
| **Export PNG** (`导出 PNG`) | Render walls to a PNG image (white background with black walls and colored start-area/disposal-center markers) |
| **Canvas Width / Height / Apply Size** (`画布宽 / 高 / 应用尺寸`) | Change canvas dimensions (range 100–10000) relative to the **upper-left anchor**. Shrinking automatically clips elements outside the boundary |

Drawing uses two clicks. The first records the starting point, mouse movement shows a dashed preview, and the second finishes the element.

### 4.4 Properties Panel (Precise Editing)

After selecting an element, type pixel coordinates directly into the second-row properties panel and **press Enter to apply**.

| Element | Properties |
|---|---|
| Line wall | `x1, y1, x2, y2` plus length (read-only) |
| Rectangular elements (rectangular wall / start area / DisposalCenter) | `x1, y1, x2, y2` (coordinates of two diagonal corners) |
| Delete Selected (`删除选中`) | Delete the currently selected element |

Rectangular coordinates are normalized automatically after editing so `top_left <= bottom_right`. Coordinates use an upper-left origin, with x pointing right and y pointing down (pixels).

### 4.5 Resizing the Canvas

- When loading JSON, the canvas automatically takes the dimensions recorded in the file.
- Manually change the Width/Height in the upper-right and click Apply Size. The upper-left (0,0) remains the anchor, changing only the right and bottom boundaries.
- Enlarging the canvas keeps elements in place and adds blank space to the right and bottom.
- Shrinking the canvas clips out-of-bounds elements (line segments and rectangles are truncated at the boundary; elements entirely outside are deleted, and segments or rectangles degenerated to a point or zero area are discarded).

> When creating a blank map, resize the canvas to the desired dimensions before drawing.

### 4.6 Example Editing Workflow

1. Use Load JSON to open the JSON produced in the previous step, for example from `walls_to_json` / `png_to_json` or an existing map JSON file in the folder.
2. Use Line Wall/Rectangular Wall to add walls, and right-click to delete unnecessary walls.
3. Mark the spawn area and disposal center with Start Area and DisposalCenter.
4. Use Select to choose an element, precisely edit its coordinates in the properties panel, and press Enter.
5. Export with Save JSON.

### 4.7 JSON Structure

```json
{
  "version": 1,
  "canvas": {"width": 1250, "height": 800, "background": "white"},
  "elements": [
    {
      "id": 1,
      "type": "line_wall",
      "points": [[0, 3], [1247, 3]],
      "thickness": 6,
      "color": "#000000"
    },
    {
      "id": 2,
      "type": "rect_wall",
      "top_left": [980, 680],
      "bottom_right": [1020, 720],
      "color": "#000000"
    },
    {
      "id": 3,
      "type": "start_area",
      "top_left": [7, 211],
      "bottom_right": [233, 394],
      "color": "#1E90FF"
    },
    {
      "id": 4,
      "type": "disposal_center",
      "top_left": [7, 7],
      "bottom_right": [233, 190],
      "color": "#228B22"
    }
  ]
}
```

> The `line_wall`, `start_area`, and `disposal_center` examples above are from `map_data/map_01.json`, and `rect_wall` is from `map_data/map_02.json`. Editor source files for all five maps are in `map_data/map_01.json` through `map_05.json` (with matching PNG filenames) and can be used to cross-check coordinates.

| Element type | Fields | Description |
|---|---|---|
| `line_wall` | `points` + `thickness` | Line wall |
| `rect_wall` | `top_left` + `bottom_right` | Rectangular obstacle |
| `start_area` | `top_left` + `bottom_right` | Start area (globally unique) |
| `disposal_center` | `top_left` + `bottom_right` | Disposal center (globally unique) |
| `no_com_zone` | `top_left` + `bottom_right` + `color` | Communication-denied zone (multiple allowed) |
| `no_gps_zone` | `top_left` + `bottom_right` + `color` | GPS-denied zone (multiple allowed) |

Zones are drawn with semi-transparent fills on the canvas and in PNG exports, before walls are rendered, so walls within zones remain visible and editable. The `color` field in the zone JSON is used only in the editor and PNG previews. Colors in the simulation are fixed by the `NoComZone` and `NoGpsZone` classes (yellow and gray, respectively).

---

## 5. Converting JSON to Map Code with json_to_map

Convert editor JSON to a Swarm-Rescue map file that can run directly.

```bash
.venv/bin/python -m swarm_rescue.tools.json_to_map <input_JSON> --name <map_name> [--maps-dir <directory>]
```

| Parameter | Required | Description |
|---|---|---|
| `input_json` | Yes | Path to the editor JSON |
| `--name` | Yes | Map name, e.g. `my_new_map`, normalized automatically to a valid module name |
| `--maps-dir` | No | Output directory, default `src/swarm_rescue/maps` |

`--name` determines the names: class `MapMyNewMap` (PascalCase with `Map` prefix), and modules `map_my_new_map.py` / `walls_my_new_map.py`.

**Generated files** (two files):

| File | Description |
|---|---|
| `map_<name>.py` | Complete map class inheriting `MapAbstract`, with its own `main()` for standalone preview |
| `walls_<name>.py` | Wall helpers `add_walls()` / `add_boxes()` and special zone helper `add_zones()` |

Example:

```bash
.venv/bin/python -m swarm_rescue.tools.json_to_map \
    /tmp/medium_edited.json \
    --name my_new_map \
    --maps-dir src/swarm_rescue/maps/
```

Output:

```json
{
  "map_py": "src/swarm_rescue/maps/map_my_new_map.py",
  "walls_py": "src/swarm_rescue/maps/walls_my_new_map.py"
}
```

### Generated Map Class Defaults

- `_max_timestep_limit = 7200`, `_max_walltime_limit = 1440` seconds.
- `number_drones` is passed through as `self._number_drones = self._number_drones_override if ... else 10`.
- The start area uses the **world coordinates of the rectangle center** in `_start_area_drones`. Drones spawn in a square formation centered nearby, with 40 px spacing.
- DisposalCenter is instantiated as `DisposalCenter` using its rectangle dimensions and center and added to the playground.
- Special zones generate `ZONE_SPECS` and `add_zones()` in JSON order. The map class calls this helper after constructing the playground (see Section 8).
- `_bombs_pos` / `_bombs_path` are empty; add simulated target positions manually later (see Section 9).

**Defaults for missing elements:** If the JSON has no start area, it defaults to a position near the lower-left corner (`margin = max(60, min(w,h)//8)`). Without a disposal center, it defaults to the lower-right corner (size `min(160, w//7) × min(120, h//6)`).

### Manual Adjustments After Generation

The generated map class can be run directly. Manually supplement the following as needed.

- `_max_timestep_limit` / `_max_walltime_limit`
- `_bombs_pos` and `_bombs_path` (simulated target layout)

---

## 6. Writing Map Classes by Hand

For precise control, you may also write map classes and wall modules manually. The repository's current `map_01.py`–`map_05.py` and corresponding `walls_*.py` files were generated by `json_to_map.py` and can serve as structural references.

### 6.1 Coordinate Systems

**World coordinate system** (for physics simulation):

- Origin `(0, 0)` at the map **center**.
- Positive X points right and positive Y points up.
- `_size_area = (width, height)` represents the world extent from `(-width/2, -height/2)` to `(width/2, height/2)`.

**Pixel coordinate system** (for the editor):

- Origin at the **upper-left corner** of the canvas.
- Positive X points right and positive Y points down.

**Coordinate conversion** (implemented in `json_to_map.py`):

```python
def _point_to_world(x: int, y: int, width: int, height: int) -> Tuple[int, int]:
    xw = int(round(x - width / 2))          # Horizontal shift by half the width
    yw = int(round(-y + height / 2))         # Vertical flip and shift by half the height
    return xw, yw
```

For a 1113×750 canvas, pixel `(557, 375)` (canvas center) → world `(0, 0)`; pixel `(0, 0)` (upper-left corner) → world `(-556, 375)`.

### 6.2 Required Map Class Fields

| Field | Type | Description |
|---|---|---|
| `_size_area` | `(int, int)` | World dimensions |
| `_max_timestep_limit` | `int` | Maximum simulation steps |
| `_max_walltime_limit` | `int` | Maximum wall-clock time (seconds), with automatic termination on timeout |
| `_start_area_drones` | `(x, y)` | Drone spawn-area **center** (world coordinates) |
| `_disposal_center` | `DisposalCenter` | Disposal center object |
| `_disposal_center_pos` | `((x, y), angle)` | Disposal center position and angle |
| `_bombs_pos` | `List[(x, y)]` | Initial simulated target positions (world coordinates) |
| `_bombs_path` | `List[List[(x, y)]]` | Simulated target patrol paths |
| `_number_bombs` | `int` | Number of targets (`len(self._bombs_pos)`) |
| `_bombs` | `List[Bomb]` | List of target objects created in `__init__` |
| `_number_drones` | `int` | Number of drones |
| `_drones_pos` | `List[((x, y), angle)]` | Drone spawn positions |
| `_drones` | `List[DroneAbstract]` | Drone instances |
| `_playground` | `ClosedPlayground` | Physics world instance |

### 6.3 Patrol Paths (_bombs_path)

Each element in `_bombs_path` is a list of waypoints for one simulated target, and the target **patrols back and forth** along these points.

```python
self._bombs_path = [
    [],                                                     # Target 0: stationary
    [(-100.0, 50.0), (100.0, -50.0)],                       # Target 1: moves between two points
    [(200.0, 100.0), (250.0, 200.0), (150.0, 200.0)],        # Target 2: triangular patrol
]
```

When creating a target, call `add_pose_to_path()` to add the initial position and every waypoint (see the template in Section 6.4).

### 6.4 Constructor Signature

```python
class MapMyNewMap(MapAbstract):
    def __init__(
        self,
        drone_type: Type[DroneAbstract],          # Controller class for this scenario
        zones_config: ZonesConfig = (),           # Device-denied zone configuration
        number_drones: int | None = None,         # Optional fleet size override
    ):
        super().__init__(drone_type, zones_config, number_drones=number_drones)
```

The launcher obtains the class with `globals().get(eval_config.map_name)` and constructs it using keyword arguments (see `launcher.py`).

### 6.5 Map Class Template (Spawn Positions and Zones)

```python
import math
import random
from typing import List, Type, Tuple

import numpy as np

from swarm_rescue.simulation.drone.drone_abstract import DroneAbstract
from swarm_rescue.simulation.drone.drone_motionless import DroneMotionless
from swarm_rescue.simulation.elements.disposal_center import DisposalCenter
from swarm_rescue.simulation.elements.bomb import Bomb
from swarm_rescue.simulation.gui_map.closed_playground import ClosedPlayground
from swarm_rescue.simulation.gui_map.map_abstract import MapAbstract
from swarm_rescue.simulation.reporting.evaluation import ZonesConfig
from swarm_rescue.simulation.utils.misc_data import MiscData
from swarm_rescue.simulation.utils.pose import Pose

from swarm_rescue.maps.walls_mynewmap import add_walls, add_boxes


class MapMyNewMap(MapAbstract):

    def __init__(
        self,
        drone_type: Type[DroneAbstract],
        zones_config: ZonesConfig = (),
        number_drones: int | None = None,
    ):
        super().__init__(drone_type, zones_config, number_drones=number_drones)

        # === Map parameters ===
        self._max_timestep_limit = 7200
        self._max_walltime_limit = 1440          # Seconds
        self._size_area = (1000, 800)

        # === Disposal center and spawn area ===
        self._disposal_center = DisposalCenter(size=(120, 200))
        self._disposal_center_pos = ((400, -300), 0)
        self._start_area_drones = (-350, -300)   # Spawn-area center (world coordinates)

        # === Simulated targets ===
        self._bombs_pos = [(0, 100), (50, -50), (-100, 0)]
        self._bombs_path = [
            [],
            [(-100.0, 100.0), (200.0, 50.0)],
            [],
        ]
        self._number_bombs = len(self._bombs_pos)
        self._bombs: List[Bomb] = []

        # === Drone spawning (square formation around the center) ===
        self._number_drones = (
            self._number_drones_override
            if self._number_drones_override is not None
            else 10
        )
        start = self._start_area_drones
        nb_per_side = math.ceil(math.sqrt(self._number_drones))
        dist = 40.0
        sx = start[0] - (nb_per_side - 1) * 0.5 * dist
        sy = start[1] - (nb_per_side - 1) * 0.5 * dist
        self._drones_pos = []
        for i in range(self._number_drones):
            x = sx + (float(i) % nb_per_side) * dist
            y = sy + math.floor(float(i) / nb_per_side) * dist
            self._drones_pos.append(((x, y), random.uniform(-math.pi, math.pi)))
        self._drones: List[DroneAbstract] = []

        # === Construct the physics world ===
        self._playground = ClosedPlayground(size=self._size_area)
        self._playground.add(self._disposal_center, self._disposal_center_pos)

        add_walls(self._playground)
        add_boxes(self._playground)
        self._explored_map.initialize_walls(self._playground)

        # === Create simulated targets ===
        for i in range(self._number_bombs):
            bomb = Bomb(disposal_center=self._disposal_center)
            self._bombs.append(bomb)
            pos = (self._bombs_pos[i], 0)
            self._playground.add(bomb, pos)
            bomb.add_pose_to_path(Pose(np.array(pos[0])))
            if i < len(self._bombs_path):
                for pt in self._bombs_path[i]:
                    bomb.add_pose_to_path(Pose(np.array(list(pt))))

        # === Create drones ===
        misc_data = MiscData(
            size_area=self._size_area,
            number_drones=self._number_drones,
            max_timestep_limit=self._max_timestep_limit,
            max_walltime_limit=self._max_walltime_limit,
        )
        for i in range(self._number_drones):
            drone = drone_type(identifier=i, misc_data=misc_data)
            self._drones.append(drone)
            self._playground.add(drone, self._drones_pos[i])
```

### 6.6 Wall Module Template

```python
"""
Wall helper module providing add_walls and add_boxes for MapMyNewMap.
"""
from swarm_rescue.simulation.elements.normal_wall import NormalWall, NormalBox


def add_boxes(playground):
    """Add rectangular obstacles (NormalBox)."""
    box = NormalBox(up_left_point=(32, 35), width=298, height=188)
    playground.add(box, box.wall_coordinates)


def add_walls(playground):
    """Add line-segment walls (NormalWall)."""
    wall = NormalWall(pos_start=(-402, 242), pos_end=(-104, 242))
    playground.add(wall, wall.wall_coordinates)
```

All coordinates are world coordinates.

- `NormalBox`: `up_left_point` (upper-left world coordinates) + `width` + `height`.
- `NormalWall`: `pos_start` + `pos_end` (world coordinates of the two segment endpoints).

---

## 7. Map Registration

### 7.1 Register in launcher.py

The map class must be imported at the top of `src/swarm_rescue/launcher.py`.

```python
from swarm_rescue.maps.map_05 import Map05
from swarm_rescue.maps.map_04 import Map04
from swarm_rescue.maps.map_01 import Map01
from swarm_rescue.maps.map_mynewmap import MapMyNewMap   # New map
```

The launcher looks up the class by name at runtime using `globals().get(eval_config.map_name)` in `launcher.py`. If the class is absent from the global namespace (not imported), an error occurs.

```
Error: Unknown map type 'MapMyNewMap' in evaluation plan!
If the 'MapMyNewMap' class exists, please check that it is imported in launcher.py.
```

### 7.2 Reference the Map in YAML Configuration

```yaml
# config/my_custom_eval_plan.yml
stat_saving_enabled: false
video_capture_enabled: false
team_mode: rescue

evaluation_plan:
  - map_name: MapMyNewMap     # Must exactly match the Python class name
    nb_rounds: 1
    config_weight: 1
    number_drones: 10         # Passed as number_drones to the map constructor
    zones_config: []          # See Section 8
```

---

## 8. zones_config and Device-Denied Zones

### 8.1 ZoneType Enumeration

Defined in `src/swarm_rescue/simulation/elements/sensor_disablers.py`.

| Enum value | Corresponding zone class | Effect |
|---|---|---|
| `NO_COM_ZONE` | `NoComZone` | Communicator disabled |
| `NO_GPS_ZONE` | `NoGpsZone` | GPS and compass unavailable |
| `KILL_ZONE` | `KillZone` | All devices disabled (drone destroyed); supported by the engine, while the map editor and `json_to_map` generate only the two zone types above |

### 8.2 Define Zones in Map JSON

Like walls, zones are part of the map data. Define them in `map_data/<name>.json` using `no_com_zone` / `no_gps_zone` elements (pixel rectangles and colors), drawn using the `NoComZone` / `NoGpsZone` tools in the map editor. `json_to_map` generates them in JSON order in `walls_<name>.py`.

```python
ZONE_SPECS = [
    ("NO_COM_ZONE", (789, 559), (-282, 260)),
    ("NO_GPS_ZONE", (856, 555), (200, 264)),
]

_ZONE_CLASSES = {"NO_COM_ZONE": NoComZone, "NO_GPS_ZONE": NoGpsZone}


def add_zones(playground, zones_config=()):
    enabled = {zone.name for zone in zones_config}
    for zone_name, size, center in ZONE_SPECS:
        if zone_name in enabled:
            playground.add(_ZONE_CLASSES[zone_name](size=size), (center, 0))
```

The map class calls the generated function without duplicating the zone coordinates.

```python
add_zones(self._playground, self._zones_config)
```

The same zone type can occur more than once (Map08 has two `NO_GPS_ZONE` regions). When `zones_config` enables that type, all of its instances are added to the playground. Zone geometry is determined by the map module, while the simulation scenario configuration determines which types are active. For example, Map10t3 defines two communication-denied zones and two GPS-denied zones, which can be enabled separately through YAML.

After modifying zones, regenerate the wall module. The generator also outputs a map class template, so protect a manually maintained `map_<name>.py` from accidental replacement.

```bash
tmp=$(mktemp -d)
.venv/bin/python -m swarm_rescue.tools.json_to_map map_data/map_09.json --name 09 --maps-dir "$tmp"
cp "$tmp/walls_09.py" src/swarm_rescue/maps/walls_09.py
```

### 8.3 Configure Zones in YAML

```yaml
zones_config: []
zones_config: [NO_COM_ZONE]
zones_config: [NO_COM_ZONE, NO_GPS_ZONE]
```

`zones_config` enables or disables zones by type: enabling a zone type activates every instance of that type in the map. The map JSON format has no `kill_zone` element type, so configuring `KILL_ZONE` will not generate any zones.

The same map can be referenced multiple times in the simulation scenario configuration with different `zones_config` values to compare behavior under different device outage conditions.

---

## 9. Simulated Targets and the Bomb Editor

### 9.1 Define _bombs_pos / _bombs_path Manually

Maintain world coordinates directly in the map class.

```python
self._bombs_pos = [(-100, 200), (50, -150), (0, 0)]
self._bombs_path = [
    [],                                # Target 0: stationary
    [(-100, 200), (50, -150)],         # Target 1: moves between two points
    [],                                # Target 2: stationary
]
```

When `len(_bombs_path) < len(_bombs_pos)`, targets without corresponding path entries are treated as stationary. Every simulated bomb needs its `disposal_center` set to the correct disposal center.

### 9.2 Using the Bomb Editor (bomb_editor)

`bomb_editor.py` provides a standalone GUI for interactively placing simulated targets on an existing map and exporting JSON, without modifying the map source code.

```bash
.venv/bin/python -m swarm_rescue.tools.bomb_editor Map01
.venv/bin/python -m swarm_rescue.tools.bomb_editor Map04 -o my_bombs.json
```

| Operation | Function |
|---|---|
| Left click | Add a simulated target at the clicked position |
| Right click | Remove the nearest target |
| J | Export targets to JSON |
| I | Import targets from JSON |
| K | Clear all targets |
| Enter | Confirm editing and begin simulation (`DroneMotionless` preview) |
| Q | Exit |

Exported JSON format:

```json
{
  "map_name": "Map01",
  "zones_config": [],
  "bombs": [
    {"x": -220, "y": 80, "theta": 0}
  ]
}
```

Compatible with `load_bombs_file()` / `bombs_from_data()`.

### 9.3 Using Target Layout JSON

First create `config/custom_eval_plan.yml`, ensuring the map corresponds to the target layout.

```yaml
team_mode: rescue
evaluation_plan:
  - map_name: Map01
    nb_rounds: 1
    number_drones: 10
    zones_config: []
```

**Method 1: Launcher manual target editing.**

```bash
.venv/bin/python -m swarm_rescue.launcher \
    --manual-bomb-edit \
    --manual-bombs-in bombs_Map01.json \
    -c config/custom_eval_plan.yml
```

**Method 2: YAML `bombs_file` configuration.**

Add the layout file to the scenario configuration above.

```yaml
team_mode: rescue
evaluation_plan:
  - map_name: Map01
    bombs_file: bombs_Map01.json
    nb_rounds: 1
    number_drones: 10
    zones_config: []
```

```bash
.venv/bin/python -m swarm_rescue.launcher \
    --bombs-file bombs_Map01.json \
    -c config/custom_eval_plan.yml
```

### 9.4 Recommended Workflow

1. Use `walls_to_json` / `png_to_json`, `map_wall_editor`, and `json_to_map` to create the map structure.
2. Use `bomb_editor` to place simulated targets interactively and export target layout JSON.
3. Configure `bombs_file` in YAML for target transport simulation.
4. Optionally copy the coordinates into the map class's `_bombs_pos` once the layout is satisfactory.

---

## 10. Running and Validating New Maps

### 10.1 Run the Simulation with Launcher

```bash
.venv/bin/python -m swarm_rescue.launcher -c config/my_custom_eval_plan.yml
```

### 10.2 Headless Mode

```bash
xvfb-run -s "-screen 0 1920x1080x24" .venv/bin/python -m swarm_rescue.launcher --headless -c config/my_custom_eval_plan.yml
```

### 10.3 Run the Generated Map Class Standalone

Map classes generated by `json_to_map.py` include a `main()` function.

```bash
.venv/bin/python src/swarm_rescue/maps/map_custom_example.py
```

### 10.4 Mouse Measurement Reference

The running GUI supports mouse measurement (`use_mouse_measure=True`). Hovering shows world coordinates, useful for determining `_bombs_pos` and spawn points.

### 10.5 Troubleshooting

- **Map class not found** — Verify that the class is imported in `launcher.py` and YAML `map_name` exactly matches the class name.
- **Walls not displayed** — Verify that the coordinates in `walls_xxx.py` fall within world bounds.
- **Simulated targets not visible** — Confirm `playground.add(bomb, pos)` was called and `Bomb(disposal_center=...)` is correct.
- **OpenGL error** — OpenGL 4.4+ / GLSL 440 is required. On systems without a GPU, use `xvfb-run` or `ClosedPlayground(..., use_shaders=False)` (with reduced performance).

---

## 11. Tool and File Reference

```
src/swarm_rescue/tools/
├── map_wall_editor.py     # GUI map editor (PySide6 / Tkinter fallback)
├── png_to_json.py         # PNG → editor JSON (vectorization)
├── walls_to_json.py       # walls_xxx.py → editor JSON
├── json_to_map.py         # Editor JSON → map_<name>.py + walls_<name>.py
├── bomb_editor.py         # Interactive simulated target placement tool
├── image_to_map.py        # Bitmap → wall code (early standalone tool)
└── map_exploration_scoring.py  # Map exploration evaluation

src/swarm_rescue/maps/
├── map_01.py / walls_01.py     # 1250×800
├── map_02.py / walls_02.py     # 1200×900
├── map_03.py / walls_03.py     # 1113×750
├── map_04.py / walls_04.py     # 1660×1122
└── map_05.py / walls_05.py     # 1200×1200

map_data/
├── map_01.json / map_01.png    # Editor sources (json_to_map inputs for the five maps above)
├── map_02.json / map_02.png
├── map_03.json / map_03.png
├── map_04.json / map_04.png
└── map_05.json / map_05.png
```

> `image_to_map.py` is an early standalone bitmap tool outside the pipeline described above. It detects black-and-white walls and generates `generated_code.py` (`add_walls` / `add_boxes`). It also prints simulated bomb positions and a disposal center coordinate snippet to the console. Its outputs do not interoperate with editor JSON. For new maps, use `png_to_json.py` and the complete editor pipeline.
