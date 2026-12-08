# Experiment N1: obstacle avoidance and replanning around unmapped obstacles

**Question.** A home is never exactly like its map: people walk about and
things get moved. Can the robot still reach a task location when something
that is **not in the saved map** is in its way? Two cases:

1. **Static:** the obstacle is already there when the goal is sent.
2. **Dynamic:** a person steps into the robot's path while it is driving.

**Short answer.**
- **Static obstacle:** the robot consistently planned a suitable path
  round the obstacle and reached its goal pose. The obstacle came from
  the live camera data in the costmap, not from the map.
- **Dynamic obstacle (a person):** in most trials the robot replanned while
  driving and reached its goal without hitting anyone. In some trials
  the test area was too narrow for a collision-free detour. There the
  robot saw it was about to collide, stopped, and aborted the goal.
  **This is the intended safe behaviour:** stopping is better than driving
  into a person.

Recorded in December 2026 on the MilkDragon base in the lab, with map set
`dec2`.

---

## 1. Why the obstacle can be avoided without being in the map

Nav2 plans on a **costmap**, not on the saved map alone. Each costmap is
built from layers (see `config/nav2.yaml`):

| Layer | Source | What it gives |
|---|---|---|
| `static_layer` | The saved RTAB-Map occupancy grid (`/map`) | Walls and furniture at the time of mapping |
| `voxel_layer` (local) / `obstacle_layer` (global) | Live OAK-D depth, ground removed (`/obstacles`, ~3–5 Hz) | Anything the camera sees **now**, including people and moved objects |
| `inflation_layer` | Computed | A 0.26 m cost margin round every obstacle (more than the 0.212 m corner radius of the 0.30 m × 0.30 m footprint) |

So a new obstacle that the camera sees appears in the costmap within a
fraction of a second, even though the map is unchanged. When the obstacle
leaves, the camera rays that pass through the free space (`ground`
source, clearing only) erase it again.

Three mechanisms then act on it:

- **Replanning.** The behaviour tree (`config/navigate_no_spin.xml`)
  recomputes the global path at **1 Hz** (`RateController hz="1.0"`), so
  a new obstacle on the path leads to a new path within about a second.
- **Local control.** The Regulated Pure Pursuit controller follows the
  path and stops the base if the path ahead would run into an obstacle.
- **Collision monitor** (an independent safety layer between the controller
  and the motors):
  - `PolygonSlow` drops to 70 % speed within ~20 cm ahead.
  - `FootprintApproach` slows the base when a collision is less than
    0.8 s away.
  - `PolygonStop` stops the base when an obstacle is within ~6 cm of
    the front edge.

If no collision-free path exists, the tree runs its recoveries (it
clears the costmaps and waits 2 s, up to 6 retries) and then
**aborts the goal**. It never drives through the obstacle.

---

## 2. Method

### 2.1 Setup
- Base-only stack: `start.sh --no-voice --no-gaze arm:=sim`, with the default
  `mouse_bno` odometry (see [N3](N3_odometry_drift.md)), localised on
  map set `dec2`.
- Goals were sent from the web console (`Go` to a saved waypoint or
  "Drive to a point"), the same MoveTo action the Task Manager uses.
- The console's costmap view (`/global_costmap/costmap`) was used to see
  what the robot perceived.

### 2.2 Conditions

| Condition | Procedure | What it tests |
|---|---|---|
| **Clear** (reference) | No obstacle besides the mapped room | The costmap as the map alone gives it |
| **Static** | An obstacle that is not in the map is placed on the straight-line route **before** the goal is sent | Planning round an obstacle known only from live perception |
| **Dynamic (person)** | The goal is sent with the route clear; while the robot drives, a person steps into its path and stands there | Replanning while moving, and safe stopping |

For each trial we recorded whether the robot reached the goal, whether it
touched the obstacle or person, and whether it stopped or aborted.

---

## 3. Results

### 3.1 The obstacle appears in the costmap, not in the map

| Without the person | With the person |
|---|---|
| ![Global costmap, clear](data/N1_obstacle_avoidance/hcr_nav_experiment_clear.png) | ![Global costmap, person in the way](data/N1_obstacle_avoidance/hcr_nav_experiment_obstacle.png) |

**Figure N1-1.** The global costmap (`/global_costmap/costmap`) in the web
console, without and with a person standing in the open area.
- Magenta: obstacle cells.
- Cyan: cells where the robot's centre would make the footprint touch an
  obstacle.
- Purple to red: inflation cost, from low to high.
- The arrows are the saved waypoints and the robot.

Left: the space between the robot, `User` and `Home` is free. Right: a
new obstacle with its own inflation ring appears there, the person, seen
live by the camera. The map underneath is the same in both screenshots.
The smaller differences elsewhere are other things the camera saw
between the two screenshots.

Original screenshots: `~/HCR_ws/report/hcr_nav_experiment_clear.png` and
`~/HCR_ws/report/hcr_nav_experiment_obstacle.png`. Copies are in
`data/N1_obstacle_avoidance/`.

### 3.2 Static obstacle
The robot **consistently** computed a path round the obstacle and reached
the goal pose without touching it. The planner treats the live obstacle
exactly like a mapped one: the path keeps outside its cyan region and
passes through the low-cost edge of the inflation where space allows.

### 3.3 Dynamic obstacle (a person)
- **Most trials:** the person appeared in the costmap as they stepped in.
  At the next replan (the tree replans every second) the global path went
  round them, and
  the robot followed the new path and **reached the goal without
  contact**.
- **Some trials:** the test area was too narrow to pass the person with
  the required clearance. The planner found no path outside the inflated
  region, or the collision monitor stopped the base because a collision was
  imminent. After the recoveries the goal was **aborted** with the robot
  stopped in front of the person.
- **No collisions** with the person occurred in any trial.

---

## 4. Analysis

- **Avoidance does not depend on the map being up to date.** The obstacle
  is avoided because live depth data goes into the costmap. This matters
  for the home-assistant use case (H1): every task starts with a drive,
  and a real home changes between mapping and use.
- **Replanning and the safety layer work at different speeds.** The
  global path is recomputed at 1 Hz from a 5 Hz costmap. At the 0.5 m/s
  top speed the robot could cover up to about 0.6 m before a new path
  exists. The collision monitor bridges that gap: it acts on every
  velocity command, slowing the robot as the person gets close and
  stopping it if they are very close. So the robot either turns onto the
  new path in time or stops first.
- **The aborts are a space limit, not a perception failure.** Each abort
  happened when no path existed with the robot's footprint and its 0.26 m
  inflation margin. Then the system did what a robot near people should
  do: it **failed safe**, stopping and reporting an aborted goal, instead
  of squeezing past. A real home with corridors wider than our test area
  would abort less often. A smaller inflation radius would also abort
  less often, at the cost of a smaller margin round people.

### Limitations
- **Counts were not logged.** Successes, aborts and collisions are
  reported qualitatively, and the costmap figure is a pair of screenshots,
  not a recorded trace. Clearance, detour length and reaction time were
  not measured.
- **Front view only.** The OAK-D sees only the front. A person
  approaching from the side or rear enters the costmap only once in view.
  The static map layer covers the walls there, but not people.
- **Small test area,** which is the reason for the aborts. The results
  only partly carry over to larger rooms.
- **One obstacle (one person) at a time.** Several moving people were
  not tested.

---

## 5. Conclusion
The navigation stack avoids obstacles that are not in the saved map, using
live depth data in the costmap. With a static obstacle it reliably
plans round it and reaches the goal. When a person walks into its path
it usually replans and still arrives. When there is not enough room it
stops and aborts rather than colliding. No collisions were observed.

---

## 6. Text for the paper

> *Obstacle avoidance.* Nav2 plans on a layered costmap that combines the
> saved RTAB-Map grid with live OAK-D depth, so obstacles absent from the
> map are still avoided (Fig. N1-1). With an unmapped obstacle placed on
> the route before the goal was sent, the robot consistently planned
> around it and reached the goal. When a person stepped into the path
> during motion, the global planner (replanning at 1 Hz) usually found a
> detour and the robot reached its goal without contact. In a confined
> test area, where no path satisfied the 0.26 m inflation margin, the
> collision monitor stopped the base and the goal was aborted rather than
> risking a collision. No collisions occurred. This fail-safe behaviour
> is desirable for a robot operating around people.

---

## 7. Files
```
experiments/navigation/
  N1_obstacle_avoidance.md                       this write-up
  data/N1_obstacle_avoidance/
    hcr_nav_experiment_clear.png                 Fig. N1-1, left: global costmap, no person
    hcr_nav_experiment_obstacle.png              Fig. N1-1, right: global costmap, person in the way
```
Configuration referred to: `config/nav2.yaml` (costmap layers, inflation,
collision monitor) and `config/navigate_no_spin.xml` (1 Hz replanning,
recoveries).
