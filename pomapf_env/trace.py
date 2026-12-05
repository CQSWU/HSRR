import gymnasium as gym
import numpy as np

TIE_KEY = "bonus_tie_ranks"


def find_grid(env):
    """Locate the underlying POGEMA grid through any wrapper stack."""
    current = env
    while current is not None:
        grid = getattr(current, "grid", None)
        if grid is not None:
            return grid
        current = getattr(current, "env", None)
    raise RuntimeError("Cannot locate the POGEMA grid.")


def global_positions(grid) -> np.ndarray:
    """Return integer [N, 2] global agent coordinates from a POGEMA grid."""
    positions = getattr(grid, "positions_xy", None)
    if positions is None and grid is not None and hasattr(grid, "get_agents_xy"):
        positions = grid.get_agents_xy()
    if positions is None:
        raise RuntimeError(
            "Shared trace requires global grid positions. Call set_env(env) after env.reset()."
        )
    return np.asarray(positions, dtype=np.int64)


def bonus_rng(seed):
    return np.random.default_rng(np.random.SeedSequence([int(seed or 0), 130913, 1]))


def draw_tie_ranks(rng, count):
    ranks = []
    # Two independent rankings break logit ties and pressure ties separately.
    for _ in range(2):
        values = rng.random((count, 5))
        ranks.append(
            np.argsort(
                np.argsort(values, axis=1, kind="stable"), axis=1, kind="stable"
            ).astype(np.float32)
        )
    return np.stack(ranks, axis=1)


class BonusRoutingObservation(gym.Wrapper):
    """Attach reproducible [2, 5] tie-breaking ranks so PPO replays Direct_route exactly."""

    def __init__(self, env, routing_seed=0):
        super().__init__(env)
        spaces = dict(env.observation_space.spaces)
        spaces[TIE_KEY] = gym.spaces.Box(0, 4, shape=(2, 5), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)
        self.num_agents = env.num_agents
        self.is_multiagent = env.is_multiagent
        self.routing_seed = int(routing_seed or 0)
        self._routing_grid = None
        self._episode_index = -1
        self._bonus_rng = None

    def _augment(self, observations):
        grid = find_grid(self.env)
        if grid is not self._routing_grid:
            self._routing_grid = grid
            self._episode_index += 1
            self._bonus_rng = bonus_rng(self.routing_seed + 65537 * self._episode_index)
        for obs, rank in zip(observations, draw_tie_ranks(self._bonus_rng, len(observations))):
            obs[TIE_KEY] = rank
        return observations

    def reset(self, **kwargs):
        observations, info = self.env.reset(**kwargs)
        return self._augment(observations), info

    def step(self, actions):
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        return self._augment(observations), rewards, terminated, truncated, infos


class SharedTrace:
    def __init__(self, rho=0.1):
        self.rho = float(rho)
        if not 0.0 < self.rho <= 1.0:
            raise ValueError("rho must be in (0, 1].")
        self.decay = 1.0 - self.rho
        self.tau = None
        self.prev_positions = None
        self._obstacle_mask = None
        self._free_mask = None
        self._padded_free_cache = {}

    def configure(self, height, width, clear=False):
        shape = (int(height), int(width))
        if self.tau is None or self.tau.shape != shape:
            self.tau = np.zeros(shape, dtype=np.float32)
        elif clear:
            self.tau.fill(0.0)
        return self.tau

    def configure_from_grid_config(self, grid_config, clear=False):
        return self.configure_from_obstacle_mask(
            self._grid_to_obstacles(grid_config.map), clear=clear
        )

    def configure_from_obstacle_mask(self, obstacle_mask, clear=False):
        obstacle_mask = np.asarray(obstacle_mask, dtype=bool)
        result = self.configure(*obstacle_mask.shape, clear=clear)
        if self._obstacle_mask is None or not np.array_equal(
            self._obstacle_mask, obstacle_mask
        ):
            self._obstacle_mask = obstacle_mask.copy()
            self._free_mask = ~self._obstacle_mask
            self._padded_free_cache.clear()
            self.tau[self._obstacle_mask] = 0.0
        return result

    def clear(self):
        if self.tau is not None:
            self.tau.fill(0.0)
        self.prev_positions = None

    def reset_episode(self, obs_batch, positions=None, radius=None):
        self._ensure_runtime(obs_batch)
        self.tau.fill(0.0)
        positions = self._positions(positions)
        self._update_trace(positions, evaporate=False)
        self.prev_positions = positions
        self.add_tau_observation(obs_batch, positions=positions, radius=radius)

    def observe_for_inference(self, obs_batch, positions=None, radius=None):
        self._ensure_runtime(obs_batch)
        positions = self._positions(positions)
        if self.prev_positions is None:
            self.reset_episode(obs_batch, positions=positions, radius=radius)
            return
        self._update_trace(positions)
        self.prev_positions = positions
        self.add_tau_observation(obs_batch, positions=positions, radius=radius)

    def observe_batch_for_inference(self, positions, radius: int) -> np.ndarray:
        """Vectorized trace update and [N, 1, 2r+1, 2r+1] relative-pressure extraction."""
        if self.tau is None:
            raise RuntimeError("ACO state is not configured yet.")
        positions = self._positions(positions)
        count = len(positions)
        if self.prev_positions is not None and len(self.prev_positions) != count:
            self.prev_positions = None
        if self.prev_positions is None:
            self.tau.fill(0.0)
            self._update_trace(positions, evaporate=False)
        else:
            self._update_trace(positions, evaporate=True)
        self.prev_positions = positions
        return self.extract_batch_local_tau(positions, int(radius))

    def extract_batch_local_tau(self, positions: np.ndarray, radius: int) -> np.ndarray:
        size = 2 * radius + 1
        height, width = self.tau.shape
        xs = positions[:, 0]
        ys = positions[:, 1]
        if len(positions) == 0:
            return np.empty((0, 1, size, size), dtype=np.float32)
        if (
            int(xs.min()) >= 0
            and int(xs.max()) < height
            and int(ys.min()) >= 0
            and int(ys.max()) < width
        ):
            tau_pad = np.pad(self.tau, radius, mode="constant", constant_values=0.0)
            free_pad = self._padded_free_cache.get((self.tau.shape, radius))
            if free_pad is None:
                base_free = (
                    np.ones(self.tau.shape, dtype=bool)
                    if self._free_mask is None
                    else self._free_mask
                )
                free_pad = np.pad(base_free, radius, mode="constant", constant_values=False)
                self._padded_free_cache[(self.tau.shape, radius)] = free_pad
            win_tau = np.lib.stride_tricks.sliding_window_view(tau_pad, (size, size))
            win_free = np.lib.stride_tricks.sliding_window_view(free_pad, (size, size))
            tau_patches = win_tau[xs, ys]
            free_patches = win_free[xs, ys]
            free_counts = free_patches.sum(axis=(1, 2), keepdims=True)
            sums = np.where(free_patches, tau_patches, 0.0).sum(axis=(1, 2), dtype=np.float64, keepdims=True)
            means = np.zeros_like(sums, dtype=np.float64)
            np.divide(sums, free_counts, out=means, where=free_counts > 0)
            pressure = np.where(free_patches, tau_patches - means.astype(np.float32), 0.0).astype(
                np.float32, copy=False
            )
            return pressure[:, np.newaxis, :, :]
        return np.stack(
            [self.extract_local_tau(int(x), int(y), radius)[np.newaxis, ...] for x, y in positions],
            axis=0,
        ).astype(np.float32, copy=False)

    def extract_local_tau_and_free_mask(self, x, y, radius):
        local, free_mask = self._local_tau_and_free_mask(x, y, int(radius))
        return self._relative_pressure(local, free_mask), free_mask

    def extract_local_tau(self, x, y, radius):
        return self.extract_local_tau_and_free_mask(x, y, radius)[0]

    def extract_local_free_mask(self, x, y, radius):
        return self._local_tau_and_free_mask(x, y, int(radius))[1]

    def add_tau_observation(
        self, obs_batch, positions=None, radius=None, include_free_mask=False
    ):
        self._ensure_runtime(obs_batch)
        positions = self._positions(positions)
        for obs, (x, y) in zip(obs_batch, positions):
            local_radius = (
                self._observation_radius(obs) if radius is None else int(radius)
            )
            tau_local, free_mask = self.extract_local_tau_and_free_mask(
                int(x), int(y), local_radius
            )
            obs["tau"] = tau_local[np.newaxis, ...].astype(np.float32, copy=False)
            if include_free_mask:
                obs["tau_free_mask"] = free_mask[np.newaxis, ...].astype(
                    np.float32, copy=False
                )

    @staticmethod
    def _observation_radius(observation):
        for key in ("obs", "obstacles"):
            if key in observation:
                return int(observation[key].shape[-1] // 2)
        raise KeyError("Tau observations require either 'obs' or 'obstacles'.")

    def _local_tau_and_free_mask(self, x, y, radius):
        size = 2 * radius + 1
        free_mask = np.zeros((size, size), dtype=bool)
        local = np.zeros((size, size), dtype=np.float32)
        height, width = self.tau.shape
        x, y = int(x), int(y)
        x0, x1 = max(0, x - radius), min(height, x + radius + 1)
        y0, y1 = max(0, y - radius), min(width, y + radius + 1)
        if x0 < x1 and y0 < y1:
            lx0, ly0 = x0 - (x - radius), y0 - (y - radius)
            crop = np.s_[lx0 : lx0 + (x1 - x0), ly0 : ly0 + (y1 - y0)]
            local[crop] = self.tau[x0:x1, y0:y1]
            free_mask[crop] = (
                True
                if self._obstacle_mask is None
                else ~self._obstacle_mask[x0:x1, y0:y1]
            )
        return local, free_mask

    def _ensure_runtime(self, obs_batch):
        if self.tau is None:
            raise RuntimeError("ACO state is not configured yet.")
        if self.prev_positions is not None and len(self.prev_positions) != len(obs_batch):
            self.prev_positions = None

    @staticmethod
    def _positions(positions):
        if positions is None:
            raise RuntimeError("Shared trace memory requires global agent positions.")
        return np.rint(np.asarray(positions, dtype=np.float32)).astype(np.int64)

    def _update_trace(self, positions, evaporate=True):
        # Decay old traces and add one to each currently occupied cell.
        if evaporate:
            self.tau *= self.decay
        if self._obstacle_mask is not None:
            self.tau[self._obstacle_mask] = 0.0
        pos = np.asarray(positions, dtype=np.int64)
        if pos.size == 0:
            return
        height, width = self.tau.shape
        xs = pos[:, 0]
        ys = pos[:, 1]
        valid = (xs >= 0) & (xs < height) & (ys >= 0) & (ys < width)
        if not np.any(valid):
            return
        vx = xs[valid]
        vy = ys[valid]
        if self._obstacle_mask is not None:
            free = ~self._obstacle_mask[vx, vy]
            vx = vx[free]
            vy = vy[free]
        if vx.size:
            uniq = np.unique(vx * width + vy)
            self.tau.ravel()[uniq] += 1.0

    @staticmethod
    def _relative_pressure(local, free_mask):
        free_values = local[free_mask]
        if free_values.size == 0:
            return np.zeros_like(local, dtype=np.float32)
        pressure = local - float(free_values.mean())
        pressure[~free_mask] = 0.0
        return pressure.astype(np.float32, copy=False)

    @staticmethod
    def _grid_to_obstacles(grid_map):
        rows = [row for row in grid_map.splitlines() if row] if isinstance(grid_map, str) else list(grid_map)
        return np.array(
            [[cell not in (0, ".", "0", False) for cell in row] for row in rows],
            dtype=bool,
        )

    def _is_obstacle(self, x, y):
        return self._obstacle_mask is not None and self._obstacle_mask[x, y]
