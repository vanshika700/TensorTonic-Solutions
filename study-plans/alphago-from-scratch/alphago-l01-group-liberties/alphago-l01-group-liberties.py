from collections import deque
import numpy as np


def go_group_liberties(board: list, row: int, col: int) -> tuple:
  grid = np.array(board, dtype=int)
  n = grid.shape[0]
  target_color = grid[row, col]

  group = set()
  liberties = set()

  queue = deque([(row, col)])
  group.add((row, col))

  directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

  while queue:
    r, c = queue.popleft()

    for dr, dc in directions:
      nr, nc = r + dr, c + dc

      if 0 <= nr < n and 0 <= nc < n:
        val = grid[nr, nc]

        if val == target_color and (nr, nc) not in group:
          group.add((nr, nc))
          queue.append((nr, nc))
        elif val == 0:
          liberties.add((nr, nc))

  sorted_group = [[r, c] for r, c in sorted(group)]
  sorted_liberties = [[r, c] for r, c in sorted(liberties)]

  return (sorted_group, sorted_liberties)

