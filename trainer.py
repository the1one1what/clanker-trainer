import heapq
import json
import math
import os
import random
from dataclasses import dataclass

STATE_FILE = "state.json"

FREE = 0
WALL = 1
DOOR_TIGHT = 2
HEAT_ZONE = 3
DYNAMIC = 4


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


def generate_house(level: int, rng: random.Random):
    size = max(18, min(14 + level * 2, 34))
    grid = [[FREE for _ in range(size)] for _ in range(size)]

    for i in range(size):
        grid[0][i] = grid[size - 1][i] = WALL
        grid[i][0] = grid[i][size - 1] = WALL

    wall_x = size // 2
    door_y = rng.randint(4, size - 5)
    for y in range(1, size - 1):
        if y == door_y:
            grid[y][wall_x] = DOOR_TIGHT if level >= 2 else FREE
        else:
            grid[y][wall_x] = WALL

    blocks = min(4 + level * 2, (size * size) // 12)
    for _ in range(blocks):
        bx = rng.randint(2, size - 3)
        by = rng.randint(2, size - 3)
        if bx == wall_x:
            continue
        grid[by][bx] = WALL

    for _ in range(min(1 + level // 2, 5)):
        hx = rng.randint(2, size - 3)
        hy = rng.randint(2, size - 3)
        if grid[hy][hx] == FREE:
            grid[hy][hx] = HEAT_ZONE

    start = (2, 2)
    goal = (size - 3, size - 3)
    clear_zone(grid, start[0], start[1], 1)
    clear_zone(grid, goal[0], goal[1], 1)

    # Keep a small landing pad on both sides of the doorway so the chassis can align
    for dx in (-1, 1):
        if 0 < wall_x + dx < size - 1:
            clear_zone(grid, wall_x + dx, door_y, 1)

    dyn_count = min(level, 4)
    for _ in range(dyn_count):
        dx = rng.randint(wall_x + 2, size - 3)
        dy = rng.randint(2, size - 3)
        if (dx, dy) != goal and grid[dy][dx] == FREE:
            grid[dy][dx] = DYNAMIC

    return grid, start, goal


def has_clearance(grid, x: int, y: int, radius: int, allow_tight_door: bool) -> bool:
    h = len(grid)
    w = len(grid[0])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                return False
            cell = grid[ny][nx]
            if cell == WALL:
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
            if cell == DYNAMIC:
                cell_penalty = 18.0
            elif cell == HEAT_ZONE:
                cell_penalty = 4.5
            elif cell == DOOR_TIGHT:
                cell_penalty = 3.0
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


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "level": 1,
        "episodes": 0,
        "wins": 0,
        "scout_passes": 0,
        "recent_results": [],
    }


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def run_training(episodes_per_batch: int = 25, seed: int = 42):
    state = load_state()
    rng = random.Random(seed + state["episodes"])

    for _ in range(episodes_per_batch):
        level = state["level"]
        grid, start, goal = generate_house(level, rng)

        path, cost = astar(grid, start, goal, CHASSIS, allow_tight_door=False)
        if path is None:
            scout_path, _ = astar(grid, start, goal, SUB_UNIT, allow_tight_door=True)
            if scout_path is not None:
                state["scout_passes"] += 1
                path, cost = astar(grid, start, goal, CHASSIS, allow_tight_door=True)

        success = path is not None
        state["episodes"] += 1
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
        f"Level={state['level']} | ScoutPasses={state['scout_passes']}"
    )


if __name__ == "__main__":
    run_training()
