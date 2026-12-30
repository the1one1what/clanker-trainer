import hashlib
import heapq
import json
import math
import os
import random
import time
from dataclasses import dataclass

STATE_FILE = os.environ.get("STATE_FILE", "state.json")
LOOP_INTERVAL_SECONDS = int(os.environ.get("LOOP_INTERVAL_SECONDS", "120"))
EPISODES_PER_BATCH = int(os.environ.get("EPISODES_PER_BATCH", "25"))
MAX_SEEN_SIGNATURES = 5000

FREE = 0
WALL = 1
DOOR_TIGHT = 2
HEAT_ZONE = 3
DYNAMIC = 4
LOCKED_DOOR = 5


@dataclass
class RobotProfile:
    name: str
    radius_cells: int
    max_step_cost: float


CHASSIS = RobotProfile(name="main_chassis", radius_cells=1, max_step_cost=50.0)
SUB_UNIT = RobotProfile(name="under_door_sub_unit", radius_cells=0, max_step_cost=20.0)


def clear_zone(grid, cx: int, cy: int, radius: int):
    size = len(grid)
    for y in range(cy - radius, cy + radius + 1):
        for x in range(cx - radius, cx + radius + 1):
            if 0 < x < size - 1 and 0 < y < size - 1:
                grid[y][x] = FREE


def layout_signature(level: int, grid, start, goal) -> str:
    payload = json.dumps(
        {"level": level, "start": start, "goal": goal, "grid": grid},
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def build_single_house(level: int, rng: random.Random):
    size = max(20, min(16 + level * 2, 40))
    grid = [[FREE for _ in range(size)] for _ in range(size)]

    for i in range(size):
        grid[0][i] = grid[size - 1][i] = WALL
        grid[i][0] = grid[i][size - 1] = WALL

    # 1 to 3 interior walls as level climbs (forces multi-room routing)
    wall_count = min(1 + (level - 1) // 2, 3)
    wall_xs = [int(size * (k + 1) / (wall_count + 1)) for k in range(wall_count)]

    doors = []
    for idx, wx in enumerate(wall_xs):
        door_y = rng.randint(4, size - 5)
        doors.append((wx, door_y))
        for y in range(1, size - 1):
            if y == door_y:
                if level >= 4 and idx == wall_count - 1 and rng.random() < 0.35:
                    grid[y][wx] = LOCKED_DOOR
                elif level >= 2:
                    grid[y][wx] = DOOR_TIGHT
                else:
                    grid[y][wx] = FREE
            else:
                grid[y][wx] = WALL

    # Clutter pillars/furniture
    blocks = min(6 + level * 3, (size * size) // 9)
    for _ in range(blocks):
        bx = rng.randint(2, size - 3)
        by = rng.randint(2, size - 3)
        if bx in wall_xs:
            continue
        grid[by][bx] = WALL

    # Thermal / occupancy zones
    heat_count = min(2 + level, 10)
    for _ in range(heat_count):
        hx = rng.randint(2, size - 3)
        hy = rng.randint(2, size - 3)
        if grid[hy][hx] == FREE:
            grid[hy][hx] = HEAT_ZONE

    start = (2, 2)
    goal = (size - 3, size - 3)
    clear_zone(grid, start[0], start[1], 1)
    clear_zone(grid, goal[0], goal[1], 1)

    for wx, dy in doors:
        for dx in (-1, 1):
            if 0 < wx + dx < size - 1:
                clear_zone(grid, wx + dx, dy, 1)

    # Dynamic obstacles with movement vectors (x, y, dx, dy)
    dyn_count = min(2 + level * 2, 12)
    movers = []
    for _ in range(dyn_count):
        dx_cell = rng.randint(2, size - 3)
        dy_cell = rng.randint(2, size - 3)
        if (dx_cell, dy_cell) != goal and grid[dy_cell][dx_cell] == FREE:
            grid[dy_cell][dx_cell] = DYNAMIC
            vx, vy = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
            movers.append([dx_cell, dy_cell, vx, vy])

    return grid, movers, start, goal


def step_dynamics(grid, movers, start, goal):
    size = len(grid)
    # Clear old dynamic markers
    for y in range(1, size - 1):
        for x in range(1, size - 1):
            if grid[y][x] == DYNAMIC:
                grid[y][x] = FREE

    for m in movers:
        x, y, vx, vy = m
        nx, ny = x + vx, y + vy
        if (
            1 <= nx < size - 1
            and 1 <= ny < size - 1
            and (nx, ny) != start
            and (nx, ny) != goal
            and grid[ny][nx] == FREE
        ):
            x, y = nx, ny
        else:
            vx, vy = -vx, -vy
            m[2], m[3] = vx, vy
            nx, ny = x + vx, y + vy
            if (
                1 <= nx < size - 1
                and 1 <= ny < size - 1
                and (nx, ny) != start
                and (nx, ny) != goal
                and grid[ny][nx] == FREE
            ):
                x, y = nx, ny
        m[0], m[1] = x, y
        grid[y][x] = DYNAMIC


def has_clearance(grid, x: int, y: int, radius: int, allow_tight_door: bool) -> bool:
    h = len(grid)
    w = len(grid[0])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                return False
            cell = grid[ny][nx]
            if cell in (WALL, LOCKED_DOOR):
                return False
            if cell == DOOR_TIGHT and not allow_tight_door:
                return False
    return True


def astar(grid, start, goal, profile: RobotProfile, allow_tight_door: bool):
    open_heap = [(0.0, start)]
    came_from = {}
    g_score = {start: 0.0}

    neighbors = [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (-1, -1, math.sqrt(2)),
    ]

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal:
            path = []
            cur = current
            while cur in came_from:
                path.append(cur)
                cur = came_from[cur]
            path.append(start)
            path.reverse()
            return path, g_score[current]

        cx, cy = current
        for dx, dy, move_cost in neighbors:
            nx, ny = cx + dx, cy + dy
            if (nx, ny) != goal and not has_clearance(
                grid, nx, ny, profile.radius_cells, allow_tight_door
            ):
                continue

            cell = grid[ny][nx]
            if cell == LOCKED_DOOR:
                continue
            if cell == DYNAMIC:
                cell_penalty = 24.0
            elif cell == HEAT_ZONE:
                cell_penalty = 6.0
            elif cell == DOOR_TIGHT:
                cell_penalty = 4.0
            else:
                cell_penalty = 0.0

            tentative = g_score[current] + move_cost + cell_penalty
            nxt = (nx, ny)
            if tentative < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative
                f_score = tentative + math.hypot(goal[0] - nx, goal[1] - ny)
                heapq.heappush(open_heap, (f_score, nxt))

    return None, float("inf")


def generate_unique_house(level: int, rng: random.Random, seen: set):
    for _ in range(40):
        grid, movers, start, goal = build_single_house(level, rng)
        sig = layout_signature(level, grid, start, goal)
        if sig not in seen:
            seen.add(sig)
            return grid, movers, start, goal, sig
    grid, movers, start, goal = build_single_house(level, rng)
    return grid, movers, start, goal, layout_signature(level, grid, start, goal)


def simulate_episode(grid, movers, start, goal, allow_tight_door: bool) -> bool:
    pos = start
    max_ticks = len(grid) * len(grid) * 2
    for _ in range(max_ticks):
        if pos == goal:
            return True
        path, _ = astar(grid, pos, goal, CHASSIS, allow_tight_door=allow_tight_door)
        if not path or len(path) < 2:
            return False
        next_pos = path[1]
        step_dynamics(grid, movers, start, goal)
        if grid[next_pos[1]][next_pos[0]] == DYNAMIC:
            # Replan next tick instead of colliding
            continue
        pos = next_pos
    return pos == goal


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data.setdefault("seen_layouts", [])
            data.setdefault("skipped_dupes", 0)
            return data
    return {
        "level": 1,
        "episodes": 0,
        "wins": 0,
        "scout_passes": 0,
        "skipped_dupes": 0,
        "recent_results": [],
        "seen_layouts": [],
    }


def save_state(state):
    state["seen_layouts"] = state["seen_layouts"][-MAX_SEEN_SIGNATURES:]
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def run_batch(episodes_per_batch: int = EPISODES_PER_BATCH, seed: int = 42):
    state = load_state()
    seen = set(state["seen_layouts"])
    rng = random.Random(seed + state["episodes"] * 7919 + int(time.time()) % 1000)

    for _ in range(episodes_per_batch):
        level = state["level"]
        before_len = len(seen)
        grid, movers, start, goal, sig = generate_unique_house(level, rng, seen)
        if len(seen) == before_len:
            state["skipped_dupes"] += 1

        allow_tight = False
        direct_path, _ = astar(grid, start, goal, CHASSIS, allow_tight_door=False)
        if direct_path is None:
            scout_path, _ = astar(grid, start, goal, SUB_UNIT, allow_tight_door=True)
            if scout_path is not None:
                state["scout_passes"] += 1
                allow_tight = True

        success = simulate_episode(grid, movers, start, goal, allow_tight_door=allow_tight)
        state["episodes"] += 1
        state["seen_layouts"].append(sig)
        if success:
            state["wins"] += 1
        state["recent_results"].append(1 if success else 0)
        state["recent_results"] = state["recent_results"][-50:]

        win_rate = sum(state["recent_results"]) / len(state["recent_results"])
        if len(state["recent_results"]) >= 20 and win_rate >= 0.85:
            state["level"] += 1
            state["recent_results"].clear()
        elif len(state["recent_results"]) >= 20 and win_rate < 0.35 and state["level"] > 1:
            state["level"] -= 1
            state["recent_results"].clear()

    save_state(state)
    rate = (state["wins"] / max(1, state["episodes"])) * 100
    print(
        f"Episodes={state['episodes']} | Wins={state['wins']} ({rate:.1f}%) | "
        f"Level={state['level']} | ScoutPasses={state['scout_passes']} | "
        f"UniqueLayouts={len(set(state['seen_layouts']))}",
        flush=True,
    )


def main():
    while True:
        run_batch()
        time.sleep(LOOP_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
