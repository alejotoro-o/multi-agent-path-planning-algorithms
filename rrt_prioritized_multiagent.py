# prioritized_rrt_multiagent.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import random

# -------------------------
# Environment helpers
# -------------------------
def distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def neighbors(p, maze):
    moves = [(0,1),(1,0),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1),(0,0)]  # 8 dirs + wait
    rows, cols = maze.shape
    for dx,dy in moves:
        x = p[0] + dx
        y = p[1] + dy
        if 0 <= x < rows and 0 <= y < cols and maze[x,y] == 0:
            yield (x,y)

# Check collision against static maze
def collision_free(p, maze):
    x,y = p
    rows,cols = maze.shape
    return (0 <= x < rows and 0 <= y < cols and maze[x,y] == 0)

# Check against time-expanded forbidden table
def valid_timestep(p, t, forbidden):
    if (p, t) in forbidden:
        return False
    return True

# -------------------------
# Prioritized Multi-Agent RRT (time-expanded)
# -------------------------
def rrt_plan_time(maze, start, goal, forbidden, max_iter=5000, max_time=200):
    start = tuple(start)
    goal = tuple(goal)
    tree_parent = {}
    tree_time = {}
    
    nodes = [(start,0)]
    tree_time[start] = 0

    for _ in range(max_iter):
        # Goal bias
        if random.random() < 0.2:
            sample = goal
        else:
            sample = (random.randrange(maze.shape[0]), random.randrange(maze.shape[1]))

        # pick nearest existing node
        near, t = min(nodes, key=lambda nt: distance(nt[0], sample))

        # expand 1 step toward sample: choose best neighbor
        best_next = None
        best_dist = float("inf")
        for nb in neighbors(near, maze):
            d = distance(nb, sample)
            if d < best_dist:
                best_dist = d
                best_next = nb

        if best_next is None:
            continue

        nt = t + 1
        if nt > max_time:
            continue

        # time constraints
        if not valid_timestep(best_next, nt, forbidden):
            continue
        # also forbid edge swap
        if ((near, best_next, t) in forbidden):
            continue

        # Add to tree
        tree_parent[(best_next, nt)] = (near,t)
        nodes.append((best_next, nt))
        tree_time[best_next] = nt

        # goal reached?
        if best_next == goal:
            return backtrace_rrt(tree_parent, (best_next, nt)), True

    return None, False

def backtrace_rrt(parent, node):
    path = []
    while node in parent or node[1] == 0:
        pos,t = node
        path.append(pos)
        if t == 0:
            break
        node = parent[node]
    return list(reversed(path))

# -------------------------
# Multi-agent Prioritized Planning
# -------------------------
def prioritized_rrt(maze, agents):
    forbidden = set()  # (pos, t) + edges ((x1,y1),(x2,y2),t)
    paths = []

    for i, a in enumerate(agents):
        print(f"Planning for Agent {i}...")
        path, ok = rrt_plan_time(maze, a['start'], a['goal'], forbidden)
        if not ok:
            print("Failed for agent:", i)
            return None

        # insert forbidden constraints for future agents
        for t in range(len(path)):
            forbidden.add((path[t], t))
            if t > 0:
                forbidden.add(((path[t-1], path[t]), t-1))

        paths.append(path)

    return paths

# -------------------------
# Maze
# -------------------------
maze = np.zeros((20,20))
maze[5:15, 10] = 1
maze[10,10] = 0
maze[12, 3:17] = 1
maze[12, 8] = 0
maze[3:5, 3:5] = 1
maze[7:9, 15:18] = 1
maze[16:18, 5:7] = 1

agents = [
    {'start':(0,0), 'goal':(19,19), 'color':'red'},
    {'start':(19,0), 'goal':(0,19), 'color':'blue'},
    {'start':(0,19), 'goal':(19,0), 'color':'green'},
    {'start':(10,0), 'goal':(10,19), 'color':'orange'},
]

print("Planning prioritized RRT paths...")
paths = prioritized_rrt(maze, agents)
if paths is None:
    raise RuntimeError("Planning failed")

print("Solution lengths:", [len(p) for p in paths])

# Equalize lengths (wait at goal)
max_len = max(len(p) for p in paths)
for i,p in enumerate(paths):
    paths[i] = p + [p[-1]]*(max_len-len(p))

# -------------------------
# Animation
# -------------------------
fig, ax = plt.subplots(figsize=(6,6))
ax.imshow(maze, cmap="gray_r")
ax.set_xticks([]); ax.set_yticks([])

agent_scatters, path_lines = [], []
for a in agents:
    s = ax.plot([], [], "o", color=a['color'], markersize=8)[0]
    l = ax.plot([], [], "-", color=a['color'], linewidth=2, alpha=0.6)[0]
    agent_scatters.append(s)
    path_lines.append(l)

def init_anim():
    for s,l in zip(agent_scatters,path_lines):
        s.set_data([],[])
        l.set_data([],[])
    return agent_scatters + path_lines

def update_anim(t):
    artists = []
    for p, s, l in zip(paths, agent_scatters, path_lines):
        pos = p[t]
        s.set_data([pos[1]], [pos[0]])
        xs, ys = zip(*p[:t+1])
        l.set_data(ys, xs)
        artists.extend([s,l])
    return artists

ani = animation.FuncAnimation(
    fig, update_anim,
    frames=max_len,
    interval=300,
    blit=True,
    init_func=init_anim,
    repeat=False
)

plt.show()
ani.save("assets/mas_rrt.gif", writer=animation.PillowWriter(fps=3))
