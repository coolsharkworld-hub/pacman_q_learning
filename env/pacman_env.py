import pygame
import random
import numpy as np
from enum import Enum

GRID_SIZE = 20
CELL_SIZE = 30
MAX_DOTS = 200
SCREEN_SIZE = GRID_SIZE * CELL_SIZE

class GhostMode(Enum):
    CHASE = 1
    SCATTER = 2
    FRIGHTENED = 3

class PacManEnv:
    def __init__(self):
        self.walls = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        self._create_walls()
        
        self.ghost_mode = GhostMode.CHASE
        self.mode_timer = 0
        self.mode_durations = {
            GhostMode.CHASE: 20,
            GhostMode.SCATTER: 1
        }
        
        self.reset()
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))

    def _create_walls(self):
        self.walls[0, :] = 1
        self.walls[-1, :] = 1
        self.walls[:, 0] = 1
        self.walls[:, -1] = 1
        self.walls[2, 2:8] = 1
        self.walls[5, 1:7] = 1
        self.walls[8:15, 4] = 1
        self.walls[14, 3:12] = 1
        self.walls[16:20, 9] = 1

    def reset(self):
        self.pacman_pos = self._find_empty_position()
        self.ghost_pos = self._find_empty_position(exclude=self.pacman_pos)
        
        empty_positions = []
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if not self.walls[x, y] and [x, y] != self.pacman_pos:
                    empty_positions.append([x, y])
        
        num_dots = min(MAX_DOTS, len(empty_positions))
        self.dots = random.sample(empty_positions, num_dots)
        
        self.score = 0
        self.ghost_mode = GhostMode.CHASE
        self.mode_timer = 0
        return self._get_state()
    
    def _find_empty_position(self, exclude=None):
        while True:
            pos = [random.randint(1, GRID_SIZE-2), random.randint(1, GRID_SIZE-2)]
            if not self.walls[pos[0], pos[1]]:
                if exclude is None or pos != list(exclude):
                    return pos

    def _move_ghost(self):
        self.mode_timer += 1
        
        if self.mode_timer > self.mode_durations[self.ghost_mode]:
            if self.ghost_mode == GhostMode.CHASE:
                self.ghost_mode = GhostMode.SCATTER
            else:
                self.ghost_mode = GhostMode.CHASE
            self.mode_timer = 0

        valid_moves = []
        for dx, dy in [(0,-1), (0,1), (-1,0), (1,0)]:
            new_pos = [self.ghost_pos[0] + dx, self.ghost_pos[1] + dy]
            if (0 <= new_pos[0] < GRID_SIZE and 
                0 <= new_pos[1] < GRID_SIZE and 
                not self.walls[new_pos[0], new_pos[1]]):
                valid_moves.append((dx, dy, new_pos))
        
        if not valid_moves:
            return

        if self.ghost_mode == GhostMode.CHASE:
            best_move = None
            min_distance = float('inf')
            for dx, dy, new_pos in valid_moves:
                distance = (abs(new_pos[0] - self.pacman_pos[0]) + 
                           abs(new_pos[1] - self.pacman_pos[1]))
                if distance < min_distance:
                    min_distance = distance
                    best_move = new_pos
            self.ghost_pos = best_move

        elif self.ghost_mode == GhostMode.SCATTER:
            target = [1, GRID_SIZE-2]
            best_move = None
            min_distance = float('inf')
            for dx, dy, new_pos in valid_moves:
                distance = (abs(new_pos[0] - target[0]) + 
                           abs(new_pos[1] - target[1]))
                if distance < min_distance:
                    min_distance = distance
                    best_move = new_pos
            self.ghost_pos = best_move

        else:  
            _, _, new_pos = random.choice(valid_moves)
            self.ghost_pos = new_pos

    def step(self, action):
        dx, dy = [(0,-1), (0,1), (-1,0), (1,0)][action]  
        new_pos = [self.pacman_pos[0] + dx, self.pacman_pos[1] + dy]

        if (0 <= new_pos[0] < GRID_SIZE and 0 <= new_pos[1] < GRID_SIZE and not self.walls[new_pos[0], new_pos[1]]):
            self.pacman_pos = new_pos

        if self.pacman_pos in self.dots:
            self.dots.remove(self.pacman_pos)
            reward = 10
        else:
            reward = -0.1

        self._move_ghost()
        
        done = False
        if self.pacman_pos == self.ghost_pos:
            reward = -100
            done = True
            
        elif len(self.dots) == 0:
            reward = 50
            done = True

        return self._get_state(), reward, done

    def _get_state(self):
        return tuple(self.pacman_pos + self.ghost_pos)

    def render(self):
        self.screen.fill((0, 0, 0))
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if self.walls[x, y]:
                    pygame.draw.rect(self.screen, (0, 0, 255),
                                   (x*CELL_SIZE, y*CELL_SIZE, CELL_SIZE, CELL_SIZE))
        
        for dot in self.dots:
            pygame.draw.circle(self.screen, (255, 255, 0),
                             (dot[0]*CELL_SIZE+15, dot[1]*CELL_SIZE+15), 5)
        
        pygame.draw.circle(self.screen, (255, 255, 0),
                         (self.pacman_pos[0]*CELL_SIZE+15, self.pacman_pos[1]*CELL_SIZE+15), 10)
        
        ghost_color = (255, 0, 0) 
        if self.ghost_mode == GhostMode.SCATTER:
            ghost_color = (255, 182, 193)  
        elif self.ghost_mode == GhostMode.FRIGHTENED:
            ghost_color = (0, 0, 255)  
        
        pygame.draw.circle(self.screen, ghost_color,
                         (self.ghost_pos[0]*CELL_SIZE+15, self.ghost_pos[1]*CELL_SIZE+15), 10)
        
        pygame.display.flip()