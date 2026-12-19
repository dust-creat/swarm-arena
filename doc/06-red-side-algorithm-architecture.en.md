# SwarmArena Red-Side Autonomous Algorithm Architecture and Implementation

[中文](06-红方自主算法架构与实现.md) | **English**

## 1. Problem Definition and Design Scope

SwarmArena integrates the multi-drone red-side autonomous control framework developed by TeamMystery with an operational 2D drone simulation platform, creating an environment for independent development and experimental validation. The central problem is how drones can independently estimate their states, collaboratively map their environment, distribute exploration and simulation tasks, and coordinate the production of complete maps and task results when map geometry is unknown, absolute positioning can fail, and communication range is limited.

The algorithm uses the `place` deployment mode by default, with deployment targets represented by `Bomb` entities in the simulator. Experiments concern 2D simulated environments and virtual tasks, with physics, targets, and operating constraints defined by the platform. The algorithm accesses only public sensors, available device states, public scene dimensions and task parameters, and messages actually received.

| Problem | Corresponding design |
|---|---|
| GPS and compass observations have correlated noise and may be interrupted | Bias-augmented EKF, odometry, relative Lidar observations, and graph optimization |
| Inter-drone localization offsets cause map inconsistencies | Source isolation, inter-drone scan constraints, map coordinate transformations, and version control |
| High-resolution mapping and efficient navigation have different requirements | Independent coarse navigation probability grids and pixel-level wall confidence |
| Limited inter-drone communication, interrupted and duplicate messages | Observation-based communication status, compressed map tiles, incremental versions, hop-by-hop propagation, and retransmission |
| Limited exploration time and potentially overlapping searches | Regional responsibility, predicted observation utility, teammate-goal overlap penalties, and stable goal selection |
| Newly discovered obstacles or unavailable local paths | D* Lite incremental repair, JPS-X search, and local motion protection |
| Delayed, failed, or inconsistent multi-drone tasks | Local task planning, inventory confirmation, task ledger, completion consensus, and submission election |

The default `Map10t3` scene contains eight drones on an 1800 × 1200 px map, with GPS-denied and communication-denied zones enabled. The platform also provides other maps and task modes. See [Simulation Operation and Scenario Configuration](01-simulation-operation-and-scenario-configuration.en.md) for experiments in different environments.

## 2. Layered Architecture of the Algorithm and Simulation Platform

```mermaid
flowchart TB
    subgraph P[Simulation Platform]
        C[Scenario YAML and map classes] --> EN[Launcher and Playground]
        EN --> IO[Sensors Communicators Actuators]
        EN --> REC[State recording and simulation analysis]
    end
    subgraph R[SwarmArena Per-Drone Controller]
        S[SensorFrame] --> L[Localization frontend]
        L --> G[GraphSLAM backend]
        G --> N[Navigation grid]
        G --> W[Pixel-level wall evidence]
        N <--> F[Map fusion and peer messages]
        W <--> F
        N --> E[Collaborative exploration]
        N --> M[Task planning and management]
        W --> M
        F --> E
        F --> M
        E --> D[Incremental and graph-search path planning]
        M --> D
        D --> T[Local tracking motion constraints and collision protection]
        T --> A[Control dictionary and execution confirmation]
        M --> H[Fleet completion state and submission election]
        F --> H
        W --> H
    end
    IO --> S
    A --> IO
    F <--> IO
    H --> REC
```

The simulation platform manages the world state, physics stepping, sensor generation, and final outputs. The red-side algorithm organizes all autonomous decision-making logic within `solutions/red/` and interacts with the platform through the public drone interface. See [System Architecture, Development and Testing](developers/05-system-architecture-and-development.en.md) for platform extensions.

### 2.1 Entry Points and Object Relationships

```text
swarm_rescue.launcher
  └─ entry_point.drone_class_for_mode("place")
       └─ solutions.my_drone_eval.drone_class_for_mode
            └─ RedDrone(DroneAbstract)
                ├─ _RedBlueController
                │   ├─ MapPoseFilter(PoseEKF)
                │   ├─ GraphSLAM / LidarOdometryLocalizer
                │   ├─ SlamNavigationGrid
                │   └─ RedSubmissionMap / OccupancyMapper / MapFusion
                ├─ CommunicationCoordinator / GroupMissionCoordinator
                ├─ MissionPlanBook / FleetSnapshot
                ├─ GlobalBombMissionPlanner / SchedulePolicy
                ├─ MissionManager / PlacementLedger / DeploymentEscape
                └─ FleetFinishCoordinator / SubmissionElection
```

The main entry points are [my_drone_eval.py](../src/swarm_rescue/solutions/my_drone_eval.py) and [red/drone.py](../src/swarm_rescue/solutions/red/drone.py). `RedDrone` inherits from `DroneAbstract`, reuses the general autonomous control components of `blue_reference_core.Controller`, and extends the data interfaces needed for red-side localization, mapping, exploration, and tasks through `_RedBlueController`.

### 2.2 Closed-Loop Execution per Frame

`RedDrone.control()` is the principal scheduling function of each drone. The diagram below simplifies the actual call sequence in the source code.

```mermaid
flowchart TD
    A[Read SensorFrame and received messages] --> B[Update pose estimate local maps and source snapshots]
    B --> C[Synchronize peer inventory plans and communication state]
    C --> D{Localization initialized?}
    D -- No --> E[Initial observations and low-speed search]
    D -- Yes --> F[Check and update tasks]
    F --> G{Inventory and valid task state}
    G -- Exploring --> H[Frontier goals and navigation]
    G -- Executing --> I[Goal path tracking]
    G -- Completed --> J[Additional mapping or completion coordination]
    E --> K[MissionManager execution confirmation]
    H --> K
    I --> K
    J --> K
    K --> L[Generate control commands and next-frame broadcast message]
    L --> M{Map submission authorized?}
    M -- Yes --> N[Output final grid]
    M -- No --> O[Return control dictionary]
```

`define_message_for_all()` returns a message-value snapshot prepared in the preceding control cycle. Each drone processes its own observed state and messages received from peers. The simulator converts motion commands into thrust and rotation, and their execution can be confirmed by the next observation.

## 3. Perception Interfaces and Data Conventions

[sensing.py](../src/swarm_rescue/solutions/red/sensing.py) encapsulates public interface data in an immutable `SensorFrame`. This structure gives localization, mapping, and decision-making consistent inputs within a frame and explicitly represents device failures, invalid numbers, and missing values.

| Field | Meaning |
|---|---|
| `step`, `walltime` | Simulation step and elapsed wall-clock time |
| `gps`, `compass` | GPS and compass observations, set to `None` when unavailable |
| `odometry` | Single-step displacement, relative displacement direction, and heading change |
| `lidar`, `ray_angles` | Read-only distance array and corresponding ray angles |
| `semantic` | Semantic type, distance, relative angle, and grasp state |
| `inventory`, `health` | Available virtual task inventory and drone health |

The default sensor configuration consists of 181 Lidar rays with a 200 px range and 35 semantic rays with a 100 px range. The corresponding constants are in [constants.py](../src/swarm_rescue/simulation/utils/constants.py).

The map center is the world-coordinate origin, x increases to the right, y increases upwards, and counterclockwise rotation is positive. All distances use simulation pixels and angles use radians. Images use the upper-left corner as their origin. The coordinate transformations in `geometry.py` convert these coordinates to map-grid indices.

## 4. Multi-Sensor Localization Frontend

### 4.1 Bias-Augmented EKF for Correlated Noise

Position, heading, and three sensor biases form a six-dimensional joint state. `PoseEKF` is implemented in [blue_reference_core.py](../src/swarm_rescue/solutions/red/blue_reference_core.py). It retains the public three-dimensional pose `x` and covariance `P` interfaces, internally maintaining `sensor_bias`, `bias_cov`, and `pose_bias_cov` to construct the full six-dimensional covariance during updates.

$$
\mathbf{x}=[x, y, \theta, b_x,b_y,b_\theta]^\mathsf{T}
$$

Let the odometry displacement observations be $d$, $\alpha$, and $\Delta\theta$. The geometric relationships of the pose prediction are

$$
\begin{aligned}
x^-_t &= x_{t-1} + d\cos(\theta_{t-1}+\alpha),\\
y^-_t &= y_{t-1} + d\sin(\theta_{t-1}+\alpha),\\
\theta^-_t &= \operatorname{wrap}(\theta_{t-1}+\Delta\theta).
\end{aligned}
$$

Position and heading covariance are propagated using the motion Jacobian and odometry-noise Jacobian. GPS and compass biases follow a first-order autoregressive model, with a bias correlation coefficient of 0.98 when the sensors are available. The corresponding bias states are held during outages.

Using the joint state, the measurement update takes the following EKF form.

$$
\begin{aligned}
\mathbf{K} &= \mathbf{P}^-\mathbf{H}^\mathsf{T}
(\mathbf{H}\mathbf{P}^-\mathbf{H}^\mathsf{T}+\mathbf{R})^{-1},\\
\mathbf{x}^+ &= \mathbf{x}^-+\mathbf{K}\mathbf{r},\\
\mathbf{P}^+ &= (\mathbf{I}-\mathbf{K}\mathbf{H})\mathbf{P}^-
(\mathbf{I}-\mathbf{K}\mathbf{H})^\mathsf{T}+\mathbf{K}\mathbf{R}\mathbf{K}^\mathsf{T}.
\end{aligned}
$$

The GPS residual incorporates position and position-bias estimates, and the compass residual is angle-wrapped. The implementation solves a linear system for the Kalman gain, updates covariance in Joseph form, and maintains a reasonable lower bound on position uncertainty. When odometry frames are missing, it temporarily uses velocity estimates and increases uncertainty, preventing repeated integration of observations after recovery.

### 4.2 Lidar-Assisted Localization

[LidarOdometryLocalizer](../src/swarm_rescue/solutions/red/lidar_localization.py) filters non-wall rays using semantic observations and estimates local orientation and relative geometry from contiguous wall surfaces. In environments that satisfy the orthogonal-wall assumption, it uses directional evidence established while the compass is available. Following compass failure, it estimates heading modulo $\pi/2$ using quadruple-angle statistics of wall tangents and resolves the directional ambiguity through continuous motion estimation.

[RelativeScanMatcher](../src/swarm_rescue/solutions/red/scan_registration.py) implements relative alignment between consecutive scans. Overlapping observations provide supplementary translational and rotational constraints. The localizer rejects unreliable updates when the geometry is insufficient, degenerate, or inconsistent. A single wall directly constrains only its normal direction, preventing unobservable motion along the wall from being treated as a reliable position correction.

## 5. Graph-Optimization SLAM and Consistency

The core modules are [graph_slam.py](../src/swarm_rescue/solutions/red/graph_slam.py), [pose_graph.py](../src/swarm_rescue/solutions/red/pose_graph.py), and [graph_scan_matcher.py](../src/swarm_rescue/solutions/red/graph_scan_matcher.py).

### 5.1 Frontend and Backend Responsibilities

`GraphSLAM` maintains a local pose graph per drone, while the frontend EKF handles continuous pose estimation. `MapPoseFilter` transforms the frontend pose into the committed map coordinate frame, and graph optimization produces the transformation between map and odometry coordinates.

$$
T_{\text{map},t} = T_{\text{map}\leftarrow\text{odom}} T_{\text{odom},t}
$$

This implementation keeps graph-optimization corrections and sensor-bias estimates independent, reducing the risk of the same observations being processed as independent information by both frontend and backend. When graph optimization is accepted, the map-coordinate transformation represents the long-term correction. The pose covariance uses the transformed frontend uncertainty with a conservative lower bound.

### 5.2 Keyframes and Graph Constraints

Graph nodes record 2D poses and associated scans. Keyframe creation is triggered by step intervals, displacement, heading change, and valid point-cloud conditions. Each drone's graph capacity is bounded at a maximum of 160 local nodes and 40 remote nodes.

| Constraint | Information source |
|---|---|
| Odometry edge | Integrated relative motion between keyframes, avoiding artificial zero-motion edges when observations are missing |
| Scan-matching edge | Relative registration of wall point clouds between adjacent keyframes |
| Sparse absolute prior | Valid raw GPS and compass observations, accounting for correlated noise and reducing repeated use of the same information |
| Local loop-closure edge | Matching overlapping scans from historical keyframes, with forward/reverse consistency and corroboration by subsequent observations |
| Inter-drone constraint | Keyframes and source information received from peer messages, with remote associations added after matching and verification |

`GraphScanMatcher` uses robust point-to-line registration (with nearest-neighbor relationships from `cKDTree`), checks matching overlap, residuals, and constraint rank, and returns the relative transformation, covariance, and diagnostic statistics. The pose graph uses sparse Jacobian structures and SciPy's `least_squares`, with the first node serving as the coordinate reference and a Huber loss reducing the influence of outlier constraints. Its abstract formulation is

$$
\min_{\{T_i\}} \sum_{(i,j)\in\mathcal E}
\rho\!\left(\Omega_{ij}^{1/2}\, e(T_i,T_j,Z_{ij})\right),
$$

where $e$ is the local coordinate error between the predicted relative pose and the measurement, and $\Omega$ is the corresponding information matrix. Absolute priors use single-node residuals. The functions `between()`, `compose()`, and `inverse()` provide consistent SE(2) transformations in the code.

### 5.3 Multi-Stage Correction Validation

```mermaid
flowchart LR
    A[Candidate pose-graph optimization] --> B[Residual reduction and deformation bounds]
    B --> C[Current pose consistency with available sensors]
    C --> D[Historical keyframe deformation check]
    D --> E[Independent scan validation]
    E --> F[Map rebuilding in private cache]
    F --> G[Revalidation with latest scan]
    G --> H[Commit new maps and coordinate epoch together]
    B -. Reject .-> I[Discard candidate correction]
    C -. Reject .-> I
    D -. Reject .-> I
    E -. Reject .-> I
    G -. Reject .-> I
```

`slam_history_gate.py` evaluates the consistency of historical keyframe translations, rotations, and adjacent-state changes. `slam_validation.py` uses held-out scans to check map wall geometry and free-ray conflicts, preventing a reduction in graph cost from degrading the actual map. `graph_slam.py` backs up optimization state and rejects candidate corrections that fail validation.

### 5.4 Atomic Map Rebuilding

`ScanArchive` in [slam_mapping.py](../src/swarm_rescue/solutions/red/slam_mapping.py) preserves observations in keyframe-local coordinates. When a trustworthy pose correction occurs, `BuildJob` replays scans in batches in a private cache, also incorporating subsequent observations. Data from the same epoch are committed to the live navigation map and the high-resolution wall map only after replay catches up with the current state and validation passes again.

After the update, invalid evidence in the old map is revoked through the version change, allowing map fusion to identify and replace old source snapshots. This transactional update keeps localization corrections, navigation maps, and final map output consistent in time and coordinates.

## 6. Dual Map Representation and High-Resolution Mapping

Conventional navigation and wall-geometry reconstruction have different requirements for accuracy, update frequency, and computation. SwarmArena independently maintains a navigation grid for decision-making and high-resolution evidence for wall output, with both map types sharing a validated pose reference.

| Representation | Module | Default resolution and purpose |
|---|---|---|
| Navigation map | `SlamNavigationGrid` / `BeliefGrid` | 12.5 px per cell, recording occupancy probability, visits, and coverage for frontier extraction, obstacle inflation, and path planning |
| Red-side coarse-grid evidence | `OccupancyMapper` | 8 px per cell, representing free, occupied, unknown, and map-fusion states |
| Red-side fine-grid evidence | `RedSubmissionMap` / `OccupancyMapper` | 1 px per pixel, recording wall confidence, non-wall evidence, and semantic exclusion regions for precise geometry reconstruction and final map output |

On the default map, the navigation grid has 96 rows × 144 columns, the red-side coarse grid has 150 rows × 225 columns, and the final map has 1200 rows × 1800 columns. Fine-grained wall evidence can therefore be retained without making every navigation search traverse the same pixel-resolution map.

### 6.1 OccupancyMapper Observation Updates

The main red-side mapping implementation is in [mapping.py](../src/swarm_rescue/solutions/red/mapping.py), with parameters provided by [settings.py](../src/swarm_rescue/solutions/red/settings.py).

1. Project Lidar observations into world coordinates using drone pose, ray distances, and angles.
2. Accumulate free-space evidence along valid rays, and occupied-space and pixel-level wall evidence around trustworthy obstacle endpoints.
3. Adjust observation weights and map-update timing using pose uncertainty; stagger update phases by drone ID to control simultaneous mapping computation peaks.
4. Use semantic observations to identify non-wall foreground and filter returns from temporary objects or drones accordingly.
5. Maintain independent non-wall evidence and exclusion masks for static disposal centers to avoid confusing them with walls.
6. Mark changed regions as tiles pending exchange and continue accumulating subsequent observations.

### 6.2 From Probabilistic Evidence to the Final Wall Map

`RedSubmissionMap` combines wall support from multiple sources into a single map confidence representation. At submission, the controller produces a binary obstacle map using a support threshold, invokes wall-geometry post-processing in `submission.py` to refine long line segments and excessively thick wall bands, and completes the simulation boundary using public scene dimensions.

The navigation map is continuously updated according to traversability and safety clearance. Its obstacle inflation and path-execution logic are independent of the final wall representation. This preserves the safety margin required for navigation while improving final map geometry.

## 7. Multi-Drone Map Fusion and Communication Coordination

### 7.1 Source-Preserving Map Fusion

In simulation areas with intermittent connectivity, repeatedly adding the entire fused maps of peers leads to double-counting. SwarmArena maintains independent data versions for each device source.

```mermaid
flowchart LR
    A[Original evidence from drone A] --> T1[Source A tile version and epoch]
    B[Original evidence from drone B] --> T2[Source B tile version and epoch]
    T1 --> X[Compression and bounded incremental broadcast]
    T2 --> X
    X --> V[Reception validation and deduplication]
    V --> F[Source-based reconstruction and snapshot alignment]
    F --> M[Fused map]
    V --> X
```

The core data types are `TileSnapshot` and `SourceState` in [fusion.py](../src/swarm_rescue/solutions/red/fusion.py).

| Data | Meaning |
|---|---|
| `source`, `tile` | Original drone ID and tile coordinates |
| `version`, `epoch` | Tile version and source coordinate epoch |
| `wall_bytes` | Compressed fine-grid wall confidence |
| `nav_log_bytes`, `nav_obs_bytes` | Compressed coarse-grid probabilities and observation flags |
| `generation`, `digest`, `pending_tiles` | Current source completeness summary, pending tile count, and related information |

The red-side wall map is partitioned into 64 × 64 px tiles. Each drone generates versioned immutable snapshots from local incremental evidence. Unchanged quantized tiles are identified by fingerprints and skipped when sending new versions. Receivers replace data according to source, tile, and version, preventing relayed messages from accumulating as new independent observations.

`MapFusion` imposes a 24 KiB budget on wall messages and a limit of four tiles per message, prioritizing versions missing from peers and scheduling round-robin retransmissions. When graph optimization changes a source coordinate epoch, map fusion uses epochs and manifests to revoke historical tiles and activate new versions. Before final fusion, layers from different sources can be aligned using inter-drone transformations.

The navigation map manages source snapshots independently through [slam_navigation.py](../src/swarm_rescue/solutions/red/slam_navigation.py), isolating local evidence from remote sources. Published data represent the drone's own independent measurements, and the live fused navigation map can always be reconstructed from the known sources.

### 7.2 Communication State and Link Recovery

[CommunicationCoordinator](../src/swarm_rescue/solutions/red/communication.py) records locally experienced communication availability, the most recent known positions with communication, and exchanged state samples. It uses these observations to establish candidate synchronization positions and recovery behavior. Communication-region geometry is based on actual observations, without access to the simulator's internal device-denied zone objects.

| Coordination module | Role |
|---|---|
| `CommunicationCoordinator` | Detects communication outages, reachable synchronization positions, and plan acknowledgment summaries |
| `GroupMissionCoordinator` | Synchronizes member state and task coordination information within locally connected teams |
| `FleetSnapshot` | Propagates actually received member, inventory, position, and task states across multiple hops |
| `MissionPlanBook` | Stores plans organized by source, selecting and forwarding them according to versions and remaining tasks |
| `PlacementLedger` | Shares confirmed execution records and suppresses duplicates |

`RedDrone` combines navigation maps, wall tiles, and task fields in a single broadcast message. During disconnection, the controller continues making autonomous decisions using its current local map and synchronizes versioned information and task states when communication is restored.

## 8. Collaborative Exploration and Goal Selection

### 8.1 Regional Responsibility

[exploration_value.py](../src/swarm_rescue/solutions/red/exploration_value.py) provides balanced exploration regions for eight drones. By default, 2D space is partitioned into eight equal-area rectangles arranged in four columns × two rows, and drone IDs determine their priority exploration regions. Navigation and subsequent tasks can cross regions to accommodate obstacle topology and local task requirements.

For other fleet sizes, the controller retains alternative responsibility schemes based on central and peripheral regions. The current eight-drone mode enables independent deployment paths, with each drone exploring its local region and exchanging maps through communication.

### 8.2 Information Gain Rate for Frontier Goals

Exploration goals come from known-space, unknown-space, and obstacle information in the navigation grid. Limited ray predictions at candidate positions estimate potentially observable unknown cells, unknown regions near walls, and low-coverage regions, while checking whether the path is actually reachable.

In the code, candidate utility is expressed as the equivalent predicted gain in new observations divided by the estimated number of future action steps. Its main structure is

$$
U(g)=\frac{P_{\mathrm{obs}}(g)\,D_{\mathrm{peer}}(g)\,[G_{\mathrm{map}}(g)+G_{\mathrm{wall}}(g)]}
{T_{\mathrm{route}}(g)+T_{\mathrm{obs}}}.
$$

Here, $G_{\mathrm{map}}$ comes from unknown and low-coverage contributions, $G_{\mathrm{wall}}$ represents additional observation value near measured walls, $P_{\mathrm{obs}}$ reflects the reduction caused by unknown portions of the route, and $D_{\mathrm{peer}}$ estimates exploration overlap using other drones' most recently broadcast goals. $T_{\mathrm{route}}$ uses geometric navigation-path length and turning cost, while $T_{\mathrm{obs}}$ represents observation overhead at the new location.

To maintain decision continuity, `select_exploration_goal()` reevaluates the current goal and a limited number of candidates. `worth_switch()` considers the relative utility improvement and future goal-switching cost, switching only when the new goal provides sufficient value. This reduces repeated replanning caused by noise, transient communication states, or local grid changes.

## 9. Path Planning, Tracking, and Motion Protection

### 9.1 Hierarchical Planners

SwarmArena handles geometric path search and local physical motion constraints separately. The navigation grid provides occupancy, unknown-space, and obstacle-inflation states. Different search backends use a common grid interface.

| Implementation | Responsibility |
|---|---|
| [dstar_lite.py](../src/swarm_rescue/solutions/red/dstar_lite.py) | Incremental search for stable goals and local path repair when maps change |
| [jps_x.py](../src/swarm_rescue/solutions/red/jps_x.py) | Conservatively pruned jump-point search on an eight-connected grid, providing a common path interface for candidate searches and fallback |
| `stable_navigation.py` | Selects the default D* Lite backend and switches search paths when unreachable, over budget, or unsupported |
| `continuous_route.py` | Adjusts paths using finer traversable clearances and provides continuous geometric refinement in narrow regions |
| `navigation_execution.py` | Tracks task-path progress, remaining distance, and recovery state |

### 9.2 D* Lite Incremental Path Repair

Stable-goal planning uses `DStarLite` by default. The implementation continuously maintains $g$ and $rhs$ for each grid node, together with a pending-update set ordered by priority keys. Its one-step consistency relationship is

$$
rhs(s)=\min_{s'\in Succ(s)}\big[c(s,s')+g(s')\big].
$$

When new obstacles are discovered, unknown states change, or the planning start moves, the existing search can be repaired by updating relevant nodes. A changed goal rebuilds the search state. Edge costs include grid movement distance and additional costs for unknown space. Diagonal movement is constrained by obstacles on both sides to prevent paths passing through wall corners. With a limited search budget, the state explicitly distinguishes results such as `reached` and `limit`.

### 9.3 JPS-X Jump-Point Search and Fallback

JPS-X uses symmetric path pruning and jump search in ordinary homogeneous grids, with conservative expansion under changes in obstacles, unknown-space costs, and temporary avoidance regions. Search reconstructs a complete grid path and follows the controller's existing `astar()` call convention. In dynamic planning scenarios, this implementation can also act as a fallback when D* Lite cannot complete its search.

### 9.4 Local Motion Control

World-coordinate goals generated by navigation are first transformed into the drone's local coordinate frame. The tracking logic in `blue_reference_core.py` computes actions using goal direction, estimated velocity, and available sensor outputs. `local_motion.py` detects wall surfaces on either side and corridor direction from Lidar, adjusting lateral motion using local geometry. With only one wall visible, it maintains the corresponding lateral constraint.

Local collision protection limits motion commands near obstacles or peers according to current observations and uses task-progress monitoring to address blockage, recovery, and replanning. The simulator receives normalized control values such as `forward`, `lateral`, and `rotation` and advances the physical motion with inertia.

## 10. Distributed Simulated Deployment Strategy and Task Execution

The red-side deployment strategy comprises **distributed plan generation, joint simulation-scenario evaluation, inventory constraints, route execution, and feedback confirmation**. In an unknown map, drones generate task locations autonomously from actual observations. The simulator represents virtual deployment targets as `Bomb` entities. A common controller manages planning, navigation, and execution states.

### 10.1 Default Deployment Configuration and Planning Timing

`RedDrone` selects task management according to fleet size. In the source code, fleets of eight or more drones enable distributed independent deployment. Each drone runs `maybe_build_local_plan()` in [local_deployment.py](../src/swarm_rescue/solutions/red/local_deployment.py) to generate its own task plan. Smaller fleets retain implementations in which a leader or a locally connected team coordinates planning.

| Configuration | Default simulation setting | Source |
|---|---|---|
| Task mode | `place` | [Scenario YAML](../config/competition_place_eval_plan.yml) |
| Scenario and fleet | `Map10t3`, eight drones | Same as above |
| Initial inventory | Two virtual targets per drone, 16 across the fleet | `initial_bombs_per_drone` |
| Time budget | 5400 simulation steps or 180 s of wall-clock runtime | [map_10t3.py](../src/swarm_rescue/maps/map_10t3.py) |
| Simulation-step trigger baseline | `DEPLOYMENT_SIM_FRACTION ≈ 0.162037`, step 875 by default | `local_deployment.py` |
| Wall-clock trigger baseline | `DEPLOYMENT_WALL_FRACTION = 0.42`, 75.6 s by default | `local_deployment.py` |
| Staggered computation and retries | Four-step offsets between adjacent IDs; regular planning checks at least 150 steps apart | `local_deployment.py` |
| Plan size | Primary task count limited by actual inventory, with two additional reserve candidates requested per drone | `maybe_build_local_plan()` |
| Localization and observation constraints | Initialized localization, valid inventory, a reachable planning origin, and observed wall evidence | `maybe_build_local_plan()` |

The algorithm uses simulation steps and wall-clock time to manage the transition from exploration to task execution. In the default scene, planning is staggered by drone identifier to reduce simultaneous expensive computation. Once the timing condition is met, localization, map evidence, and inventory are still checked. Exploration and subsequent retries remain available when these conditions are unsatisfied.

`ObservedClock` in [planning_schedule.py](../src/swarm_rescue/solutions/red/planning_schedule.py) estimates simulation progress from actual runtime samples. `SchedulePolicy` provides plan viability checks and time-budget management. Retry frequency also adapts to the computation time of the preceding planning attempt. These settings describe computational and task-scheduling conditions of the simulation experiment.

### 10.2 Principles and Implementation of Joint Evaluation

`GlobalBombMissionPlanner` in [global_placement.py](../src/swarm_rescue/solutions/red/global_placement.py) integrates map observations, virtual wall coverage evaluation, and blue-side carrying simulation reference evaluation within the same plan-generation module. During planning, the two evaluation types use the same observed environment and task records. Separate feasibility and execution-management modules handle inventory, map traversability, and task state.

#### 10.2.1 Principles of the Two Evaluation Branches

The design uses multi-criteria joint evaluation. The virtual coverage branch describes simulated coverage contributions within the observed environment, while the carrying reference branch describes reachability and task constraints in the simulated navigation scenario. Because they use different units, the planner organizes dimensionless evaluation data using scenario reference quantities and task budgets for a common evaluation interface.

| Evaluation branch | Data basis | Meaning |
|---|---|---|
| Map observations and coverage | Wall support corrected by SLAM and fused across drones | Virtual coverage contributions and confidence information for observed walls |
| Blue-side carrying simulation reference | Observed navigation grid and public simulated disposal-center information | Reference reachability states and environmental constraints in simulated carrying mode |
| Feasibility checks | Navigation grid, task records, inventory, and current pose estimate | Whether a plan has the information and conditions required for normal execution |

The two branches share map evidence obtained from sensors. `OccupancyMapper` and `RedSubmissionMap` provide wall evidence, while `SlamNavigationGrid` provides the navigation representation. Semantic observations distinguish non-wall categories, and map fusion preserves evidence sources, versions, and coordinate epochs. The resulting evaluation is an estimate under the current observation state, with final results verified against simulator records.

`ThickWallInference` provides an observed-map geometric representation for the wall branch. `BlueAccessModel` provides grid-based environmental states for the carrying reference branch. For virtual coverage, the platform uses set coverage, counting each pixel only once in the union. For carrying reference evaluation, the platform records simulated navigation states and actual completed carrying-task results separately. Both evaluations use simulation pixel coordinates and platform-defined object models.

#### 10.2.2 Module Relationships and Data Flow

```mermaid
flowchart TB
    subgraph OBS[Observation layer]
        S[SensorFrame] --> L[Localization and SLAM]
        L --> W[OccupancyMapper / RedSubmissionMap]
        L --> N[SlamNavigationGrid]
        W <--> F[MapFusion]
        N <--> F
    end
    subgraph EVAL[Controller-side simulation evaluation]
        W --> T[ThickWallInference]
        N --> T
        N --> A[BlueAccessModel]
        T --> G[GlobalBombMissionPlanner]
        A --> G
        M[MissionPlanBook / PlacementLedger] --> G
        G --> P[Plan management and diagnostics]
        P --> M
    end
    subgraph RUN[Execution and simulator evaluation]
        P --> R[Navigation and MissionManager]
        R --> H[Simulation state and task records]
        H --> J[PlaceScoreManager]
        Q[Simulator ground-truth map] --> J
        J --> O[Coverage and map analysis / component metrics]
        B[Independent carrying simulation results] --> J
    end
```

| Module | Main responsibility and data relationships |
|---|---|
| [mapping.py](../src/swarm_rescue/solutions/red/mapping.py), [fusion.py](../src/swarm_rescue/solutions/red/fusion.py) | Organize multi-drone observations into traceable wall evidence used as map input for planning evaluation |
| [slam_navigation.py](../src/swarm_rescue/solutions/red/slam_navigation.py) | Provides source-independent navigation grids and fused results for navigation and evaluation components |
| [thickwall.py](../src/swarm_rescue/solutions/red/thickwall.py) | Processes wall-geometry observations in simulation maps and provides a map representation for coverage evaluation |
| [blue_access.py](../src/swarm_rescue/solutions/red/blue_access.py) | Constructs a blue-side carrying-scenario reference model from observed grids |
| [global_placement.py](../src/swarm_rescue/solutions/red/global_placement.py) | Manages both evaluations, virtual task plans, inventory, and plan diagnostic statistics |
| [local_deployment.py](../src/swarm_rescue/solutions/red/local_deployment.py), [planning_schedule.py](../src/swarm_rescue/solutions/red/planning_schedule.py) | Manage simulation planning timing, feasibility checks, and local plan commitment |
| [mission.py](../src/swarm_rescue/solutions/red/mission.py), [placement_ledger.py](../src/swarm_rescue/solutions/red/placement_ledger.py) | Confirm tasks from actual inventory feedback and maintain completed-task records |
| [place_score_manager.py](../src/swarm_rescue/simulation/reporting/place_score_manager.py), [bombs_io.py](../src/swarm_rescue/simulation/reporting/bombs_io.py) | Read actual simulation results, calculate component metrics, and generate corresponding analysis images |

In the diagram, the simulator's ground-truth map and independent carrying results enter only the platform's result evaluation layer. During execution, the red-side algorithm builds its own map and task states from sensor observations. This allows differences between controller estimates and the final evaluation to be observed within the same experiment.

#### 10.2.3 Reading Simulation Evaluation Results

At the end of a `place` simulation round, the launcher passes the actual retained virtual target layout, submitted map, ground-truth wall grid, and runtime to `PlaceScoreManager.compute_phase1_score()`. The platform records these metrics separately.

| Output field | Experimental meaning |
|---|---|
| `score_map`, `map_breakdown` | Quality of the submitted map relative to ground truth and its error components |
| `score_wall`, `wall_breakdown` | Coverage evaluation of the completed virtual layout in the current simulated scenario and its components |
| `bomb_breakdown.placement_completion` | Completion ratio of retained targets to the scenario's expected inventory |
| `score_bomb`, `bomb_breakdown` | Evaluation results and records from independent reference carrying simulations |
| `score_time`, `time_breakdown` | Task runtime and the platform's time evaluation |
| `score_exploration_trajectory` | Trajectory exploration extent for supplementary analysis |
| `score_status` | Evaluation status, distinguishing `partial` and `final` |

Raw virtual wall coverage and the platform's normalized coverage score are different quantities, with corresponding information displayed in the analysis image legend. Internal blue-side carrying reference estimates and evaluation results obtained from independent reference carrying runs should likewise be read separately. A local red-side simulation normally returns `score_status=partial` in the first phase, with `bomb_breakdown.pending=true` and `score_bomb` holding a placeholder while reference data are pending. The platform provides `compute_bomb_score()` and `merge_final_score()` to process existing independent reference run results and form the final evaluation.

After an experiment, the `[red-local-plan]` plan-check logs, actual layout JSON, `*_exploration_diff.png`, `*_wall_destruction.png`, and state recording files provide a record of map observations, plan commitment, action confirmation, and simulator evaluation. See [Simulation Results and Replay](03-results-and-replay.en.md) for output formats and replay operation.

For example, the single `Map10t3` run recorded in Section 12 completed 16/16 virtual tasks, with a 97.7% wall mapping score, a 98.3% trajectory exploration rate, and a 72.0% simulation coverage metric. These are distinct metrics from the same run. The record does not provide an independent reference carrying component result.

### 10.3 Individual Plans and Multi-Drone Coordination

```mermaid
flowchart TD
    A[Local observations and fused maps] --> B[Planning trigger and viability checks]
    C[Received plans and confirmed tasks] --> D[Candidate task evaluation]
    B --> D
    D --> E[Generate primary tasks and reserve candidates]
    E --> F[Validate and store versioned plans]
    F --> G[Navigation and execution state management]
    G --> H[Read inventory feedback]
    H --> I{Task confirmed?}
    I -- Yes --> J[Update ledger and remaining inventory]
    I -- No --> K[Update task state or use a reserve candidate]
    K --> G
    J --> L[Broadcast execution state and plans]
```

In the default eight-drone mode, each drone generates its plan independently and uses messages from other members to synchronize plans and confirmation records. Each plan has an explicit drone owner, primary tasks are linked to inventory, and reserve candidates handle invalidated tasks and execution exceptions. The known traversable connected region containing the planning origin is used to assess plan feasibility.

Each plan is packaged by `GlobalBombMissionPlanner` and exchanged through `MissionPlanBook` and communication messages. Its data format includes:

| Field | Meaning |
|---|---|
| `source`, `step`, `epoch` | Plan source, creation step, and version |
| `digest`, `protocol` | Plan digest and protocol identifier |
| `member_mask` | Associated member bitmask, containing only the local drone in independent mode |
| `sites`, `primary_count` | Candidate task records and primary task count |
| `wall_value_total`, `predicted_covered` | Simulation evaluation diagnostics |

Tasks are separated into primary tasks and reserve candidates. The controller validates received plans and retains versions by source. During execution, it skips completed or failed tasks and maintains local progress. Provisional peer reservations and confirmed records are handled separately to support synchronization after communication recovery and retrying infeasible plans.

The `[red-local-plan]` log provides diagnostic information. `reason` describes the planning trigger or the reason checks failed, `primary_count` reports the number of primary tasks, `commit` indicates whether the plan passed viability checks and was committed, `known` reports the known-map fraction, and `plan_ms` records planning time. Plan commitment and task execution success are separate states.

### 10.4 Closed-Loop Task Execution Confirmation

```mermaid
stateDiagram-v2
    [*] --> Explore
    Explore --> Plan: Planning conditions met
    Plan --> Navigate: Executable task available
    Plan --> Explore: Await more observations
    Navigate --> Act: Action execution conditions met
    Navigate --> Replan: Blocked or task invalid
    Act --> Confirm: Await inventory feedback
    Confirm --> Navigate: Action confirmed and tasks remain
    Confirm --> Replan: Action failed or goal conflict
    Replan --> Navigate: Task path updated
    Confirm --> Finish: Local tasks completed
    Finish --> Submit: Fleet submission authorized
    Submit --> [*]
```

[MissionManager](../src/swarm_rescue/solutions/red/mission.py) manages each drone's unconfirmed actions and inventory changes. A deployment action uses the rising edge of `place_bomb` in the control interface. Task success is subsequently confirmed by inventory changes in the sensor snapshot. Sending an action enters a pending-confirmation state; only after confirmation is it recorded as a completion event in the shared `PlacementLedger`. If execution fails, tasks conflict, or a path remains blocked, the controller can update the task and replan.

`deployment_escape.py` manages short-term motion recovery after an action, then returns control to general navigation. `navigation_execution.py` records execution progress, and `MissionPlanBook` preserves validated source plans and the basis for selecting remaining local tasks. Task plans, actual execution states, and final outputs thus form a closed loop within the same control cycle.

## 11. Fleet Completion Consensus and Map Output

### 11.1 Hop-by-Hop Completion Synchronization

[FleetFinishCoordinator](../src/swarm_rescue/solutions/red/finishing.py) represents each drone's completion state as a bitmask. Once a drone completes all local inventory tasks and has no pending actions, it broadcasts its completion bit. Receivers merge completion states from valid messages.

$$
M_{\mathrm{local}} \leftarrow M_{\mathrm{local}}\;\operatorname{OR}\;M_{\mathrm{peer}}.
$$

This representation allows completion information for the entire fleet to propagate through communication relays. In the current default logic, a drone can perform bounded supplementary exploration after local completion, then enter completion synchronization or a stationary state while waiting for fleet submission conditions.

### 11.2 Map Submission Election

`SubmissionElection` is implemented in [submission.py](../src/swarm_rescue/solutions/red/submission.py). Candidate records include a timestamp, fused coverage, source completeness, tile count, pending count, local coverage, and drone ID. Drones broadcast validated candidate values and use deterministic ranking to select a suitable map submission node.

Ranking prioritizes higher fused coverage quality, using complete data sources, available tiles, and local map quality to resolve ties. Actual submission authorization also considers task completion, communication synchronization, and time-budget status, balancing useful output under incomplete communication with map-data completeness.

### 11.3 Final Output

When a drone receives submission authorization, `RedDrone._submission_grid()` obtains fused wall confidence, produces a binary map, refines wall-line geometry, and applies the public scene boundaries. The map is then delivered to the simulator through `submit_exploration_map(grid)`. Layouts, maps, and replays are saved by the platform's output management module.

## 12. Experimental Platform and Result Validation

### 12.1 Simulation Platform Support

The red-side algorithm integrates with the platform through the public controller interface. The platform loads maps such as `Map10t3`, generates sensor observations and special zones, advances physical state, simulates limited communication, and provides tools for evaluating algorithm output against ground-truth maps.

| Platform entry point | Function |
|---|---|
| `launcher.py` / YAML | Select maps, fleet size, scenario mode, and output configuration |
| `simulation/drone/` / `ray_sensors/` | Simulate motion, device states, sensors, and communication |
| `simulation/gui_map/` | GUI, headless execution, collisions, and state replay |
| `maps/` / `map_data/` | Map classes and source map data |
| `tools/map_wall_editor.py` | Visually edit custom maps |
| `simulation/reporting/` | Record runtime state, evaluate maps, and save results |

This platform organization allows the same map to be used for testing different red-side controller versions. Maps and special zones can also be changed to compare algorithm behavior. Carrying mode provides another executable task type, supporting further simulation experiments after the red side has produced a layout. See [System Architecture, Development and Testing](developers/05-system-architecture-and-development.en.md) for complete scenario operation, engine modules, and test directories.

### 12.2 Single-Run Test Configuration

| Item | Actual test configuration |
|---|---|
| Scenario | `Map10t3` |
| Scene dimensions | 1800 × 1200 px |
| Drone count | 8 |
| Total virtual deployment inventory | 16 |
| Special zones | GPS-denied, communication-denied |
| Run mode | Headless simulation with sensor restrictions enabled |
| Run limit | 5400 steps or 180 s |

### 12.3 Single-Run Results

| Metric | Value |
|---|---:|
| Completed simulated deployment tasks | 16/16 |
| Wall mapping score | 97.7% |
| Trajectory exploration rate | 98.3% |
| Simulation coverage metric | 72.0% |
| Drone loss rate | 0% |
| Average remaining health | 80.0% |
| Final step | 2182 |
| Actual elapsed time | 138 s |

![Actual Map10t3 mapping output and map evaluation](assets/map10t3-mapping-result.png)

This run ended normally through the final map election and produced a 2181-frame state recording, a layout JSON containing coordinates of 16 virtual deployment targets, a complete pixel-resolution grid map, and image analysis data. The mapping metric in the figure is 0.9769, calculated from wall-hit contributions and position-error deductions. The simulator calculates trajectory exploration rate from runtime behavior, which measures a different aspect from output wall-map quality.

![Map10t3 simulated task positions and coverage analysis for this run](assets/map10t3-coverage-result.png)

The coverage figure shows the relationships between this run's simulated targets and their corresponding virtual coverage regions. The simulation analysis module generated the figure from the actual output layout. The table reports data from one actual run, suitable for observing end-to-end integration behavior. Stability and cross-map performance require multiple maps, repeated runs, and independent statistical analysis.

### 12.4 Running and Diagnostics

```powershell
.\.venv\Scripts\python.exe -m swarm_rescue.launcher -c config/competition_place_eval_plan.yml --competition
```

Enable state recording in the configuration and use `--replay <recording.npz>` to inspect multi-drone behavior. Common controller logs include

| Log | Diagnostic content |
|---|---|
| `[red-explore-role]` | Assigned exploration region and fleet role |
| `[red-slam-reject]` | Rejected graph-optimization candidates and geometry-validation reasons |
| `[red-local-plan]` | Current task-plan creation conditions, feasibility, and planning time |
| `[red-navigation-complete]` | Completed navigation-task steps, time, and recovery count |
| `[red-navigation-retarget]` | Task goal updated following navigation progress failure |
| `[red-placement-retarget]` | Task goal adjustment due to execution failure or a newly identified conflict |
| `[red-v1]` | Final map output, election, map sources, and controller diagnostic statistics |

The algorithm supports switching the stable-navigation backend via the `SWARM_RED_STABLE_PLANNER` environment variable, making it possible to compare search implementations in the same scenario. Experimental records should retain map version, algorithm commit, configuration, and complete state recordings. See [Results and Replay](03-results-and-replay.en.md) for replay and output details.

## 13. Complete Red-Side Code Module Index

All modules are located under [`src/swarm_rescue/solutions/red/`](../src/swarm_rescue/solutions/red/). The following index covers all 44 Python files. Some reusable components or independent auxiliary implementations remain in the package. The default eight-drone control chain follows the actual call relationships in `drone.py`.

| Category | File | Principal implementation responsibility |
|---|---|---|
| Control entry | `__init__.py` | Red-side algorithm package entry |
| Control entry | `drone.py` | `RedDrone`, general controller extensions, and per-frame multi-module scheduling |
| Observations and parameters | `sensing.py` | `SensorFrame` and sensor-reading validation |
| Observations and parameters | `geometry.py` | Angle handling and coordinate transformations |
| Observations and parameters | `settings.py` | Red-side map resolutions, updates, and confidence parameters |
| General control foundation | `blue_reference_core.py` | `PoseEKF`, `BeliefGrid`, control, path interfaces, and tracking logic |
| Localization and SLAM | `lidar_localization.py` | Lidar-assisted localization and wall-geometry constraints |
| Localization and SLAM | `scan_registration.py` | Relative scan registration |
| Localization and SLAM | `graph_scan_matcher.py` | Point-to-line registration for graph constraints |
| Localization and SLAM | `graph_slam.py` | Pose-graph coordination, keyframes, constraints, and map-correction workflow |
| Localization and SLAM | `pose_graph.py` | SE(2) pose graph, constraint representation, and robust solving |
| Localization and SLAM | `slam_history_gate.py` | Historical trajectory deformation checks |
| Localization and SLAM | `slam_validation.py` | Held-out scan and free-space consistency validation |
| Localization and SLAM | `slam_mapping.py` | Scan archiving, map replay, and epoch commits |
| Mapping | `mapping.py` | Occupancy probabilities, fine wall and non-wall evidence |
| Mapping | `red_mapping_grid.py` | Red-side map adaptation and independent `RedSubmissionMap` |
| Mapping | `slam_navigation.py` | Source-independent navigation snapshots and coordinate alignment |
| Mapping | `fusion.py` | Tile versions, source states, compression, exchange, and fusion |
| Mapping | `fine_wall.py` | Independent auxiliary fine-grained wall representation |
| Exploration and navigation | `exploration_value.py` | Regional responsibility, predicted observation utility, and goal switching |
| Exploration and navigation | `dstar_lite.py` | Incremental D* Lite backend |
| Exploration and navigation | `jps_x.py` | JPS-X jump-point search with conservative expansion |
| Exploration and navigation | `stable_navigation.py` | Stable-goal planning, fallback, and diagnostics |
| Exploration and navigation | `continuous_route.py` | Continuous path refinement in narrow traversable gaps |
| Exploration and navigation | `local_motion.py` | Lidar corridor detection and local motion constraints |
| Exploration and navigation | `navigation_execution.py` | Execution progress, remaining distance, and state recovery |
| Exploration and navigation | `route_quality.py` | Independent route-quality diagnostic helpers |
| Communication and coordination | `communication.py` | Communication observation synchronization, recovery behavior, and acknowledgment summaries |
| Communication and coordination | `group_mission.py` | Peer coordination and versioned mission plan book |
| Communication and coordination | `fleet_snapshot.py` | Hop-by-hop propagation of fleet state snapshots |
| Communication and coordination | `crossing.py` | Cross-region coordination in alternative fleet organizations |
| Communication and coordination | `coordination.py` | Independent reference implementation of fleet coordination |
| Task planning and execution | `planning_schedule.py` | Time sampling, planning conditions, and execution budget |
| Task planning and execution | `global_placement.py` | Simulation task candidates, plans, and capacity management |
| Task planning and execution | `local_deployment.py` | Distributed per-drone plan generation for the default eight-drone fleet |
| Task planning and execution | `fleet_assignment.py` | Navigation-network costs and route-task assignment |
| Task planning and execution | `mission.py` | Per-drone task state and inventory confirmation |
| Task planning and execution | `placement_ledger.py` | Confirmation records and shared multi-drone task ledger |
| Task planning and execution | `deployment_escape.py` | Short-term post-action motion recovery |
| Task planning and execution | `thickwall.py` | Geometry evidence analysis for simulated map walls |
| Task planning and execution | `blue_access.py` | Reachability reference model for simulated carrying scenarios |
| Task planning and execution | `shadow_field.py` | Independent auxiliary simulation-scenario value analysis |
| Completion and output | `finishing.py` | Completion bitmasks, hop-by-hop propagation, and finish synchronization |
| Completion and output | `submission.py` | Map post-processing, deterministic candidate selection, and submission authorization |

## 14. Entry Points for Derivative Development

| Research direction | Suggested implementation entry points |
|---|---|
| Localization and GPS-denied performance | `PoseEKF`, `LidarOdometryLocalizer`, `GraphSLAM` |
| Map reconstruction and robust fusion | `OccupancyMapper`, `ScanArchive`, `MapFusion` |
| Exploration efficiency and distributed coordination | `select_exploration_goal()`, `CommunicationCoordinator` |
| Navigation speed and robustness | `DStarLite`, `JPSXPlanner`, `StableTrial`, corridor tracking |
| Simulation task execution | `SchedulePolicy`, `MissionManager`, `maybe_build_local_plan()` |
| Completion and output reliability | `FleetFinishCoordinator`, `SubmissionElection` |

The functionality of each module can be observed on existing maps, with reproducible experiments supported by the platform's scenario configuration, fixed layouts, recorded replays, and state diagnostics. Developers can start with [Drone Control and Interfaces](02-drone-control-and-interfaces.en.md) to understand public inputs and outputs, then use [System Architecture, Development and Testing](developers/05-system-architecture-and-development.en.md) to extend the platform.

When copying, modifying, or distributing copies or substantial portions of this red-side framework, the complete copyright notice of TeamMystery (dust-creat), including the [original SwarmArena repository link](https://github.com/dust-creat/swarm-arena), and the MIT license notice must be preserved. See the [red-side algorithm LICENSE](../src/swarm_rescue/solutions/red/LICENSE) for the license text and [Derivative Work and Citation](../README.en.md#9-derivative-work-and-citation) and [CITATION.cff](../CITATION.cff) for attribution and citation formats.
