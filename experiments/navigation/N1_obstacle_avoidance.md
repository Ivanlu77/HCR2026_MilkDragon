# Experiment N1: obstacle avoidance and replanning around unmapped obstacles

**Question.** A home is never exactly like its map: people walk about and
things get moved. Can the robot still reach a task location when something
that is **not in the saved map** is in its way? Two cases:

1. **Static:** the obstacle is already there when the goal is sent.
2. **Dynamic:** a person steps into the robot's path while it is driving.

**Short answer.**
- **Static obstacle (a person standing still on the path):** the robot
  planned round them and reached its goal in **9 of 10** trials. The
  obstacle came from the live camera data in the costmap, not from the map.
- **Dynamic obstacle (a person stepping into the path while it drives):**
  the robot replanned and reached its goal in **7 of 10** trials.
- **All 4 failures were safe aborts. There were no collisions in 20 trials.**
  Where the test area was too narrow for a collision-free detour, the robot
  detected the imminent collision, stopped short of the person and aborted
  the goal. **This is the intended safe behaviour:** stopping is better
  than driving into a person.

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
| **Static** (10 trials) | A person who is not in the map stands still on the straight-line route **before** the goal is sent | Planning round an obstacle known only from live perception |
| **Dynamic** (10 trials) | The goal is sent with the route clear; while the robot drives, a person steps into its path and stands there | Replanning while moving, and safe stopping |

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

### 3.2 Outcomes

| Condition | Reached goal | 95 % CI (Wilson) | Safe aborts | Collisions |
|---|---|---|---|---|
| Static (person standing) | 9 / 10 | 60–98 % | 1 | 0 |
| Dynamic (person steps in) | 7 / 10 | 40–89 % | 3 | 0 |
| **All** | **16 / 20** | 58–92 % | 4 | **0** (95 % CI 0–16 %) |

The two conditions do not differ significantly (Fisher's exact test,
p = 0.58). With 10 trials each, only a large difference could have been
detected.

### 3.3 Static obstacle
In 9 of 10 trials the robot computed a path round the person and reached
the goal pose without touching them. The planner treats the live obstacle
exactly like a mapped one: the path keeps outside its cyan region and
passes through the low-cost edge of the inflation where space allows.

### 3.4 Dynamic obstacle (a person)
- **7 of 10 trials:** the person appeared in the costmap as they stepped in.
  At the next replan (the tree replans every second) the global path went
  round them, and
  the robot followed the new path and **reached the goal without
  contact**.
- **3 of 10 trials** (and the one static failure): the test area was too narrow to pass the person with
  the required clearance. The planner found no path outside the inflated
  region, or the collision monitor stopped the base because a collision was
  imminent. After the recoveries the goal was **aborted** with the robot
  stopped in front of the person.
- **No collisions** with the person occurred in any of the 20 trials.

---

## 4. Analysis

- **Avoidance does not depend on the map being up to date.** The obstacle
  is avoided because live depth data goes into the costmap. This matters
  for the home-assistant use case (H1): every task starts with a drive,
  and a real home changes between mapping and use.
- **Replanning and the safety layer work at different speeds.** The
  global path is recomputed at 1 Hz from a 5 Hz costmap. Nav2 asks for
  0.5 m/s, but the wheel servos cap the base at about 0.26 m/s, so the
  robot could cover up to about 0.3 m before a new path exists. The collision monitor bridges that gap: it acts on every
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
- **Only outcomes were recorded,** by the experimenter. The costmap figure
  is a pair of screenshots, not a recorded trace. Clearance, detour length
  and reaction time were not measured, and the person's timing and position
  were not standardised.
- **Small samples.** 0 collisions in 20 trials bounds the collision rate
  only below about 16 % (95 % CI).
- **Front view only.** The OAK-D sees only the front. A person
  approaching from the side or rear enters the costmap only once in view.
  The static map layer covers the walls there, but not people.
- **Small test area** (free space about 1.65 m × 1.55 m), which is the reason for the aborts. The results
  only partly carry over to larger rooms.
- **One obstacle (one person) at a time.** Several moving people were
  not tested.

---

## 5. Conclusion
The navigation stack avoids obstacles that are not in the saved map, using
live depth data in the costmap. With a static obstacle it reliably
plans round it and reaches the goal (9/10). When a person walks into its
path it usually replans and still arrives (7/10). When there is not enough
room it stops and aborts rather than colliding: all 4 failures were safe
aborts, and there were no collisions in 20 trials.

---

## 6. Text for the paper

> *Obstacle avoidance.* Nav2 plans on a layered costmap that combines the
> saved RTAB-Map grid with live OAK-D depth, so obstacles absent from the
> map are still avoided (Fig. N1-1). With an unmapped obstacle placed on
> the route (a person standing still) before the goal was sent, the robot
> planned around it and reached the goal in 9 of 10 trials. When a person
> stepped into the path during motion, the global planner (replanning at
> 1 Hz) found a detour and the robot reached its goal in 7 of 10 trials.
> All four failures occurred where the confined test area left no path
> satisfying the 0.26 m inflation margin: the robot stopped short of the
> person and the goal was aborted. No collisions occurred in 20 trials. This fail-safe behaviour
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
