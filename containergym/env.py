import json
from math import floor
from typing import Union

import gymnasium as gym
import gymnasium.spaces as spaces
import numpy as np
import matplotlib.pyplot as plt

from containergym.reward import RewardEvaluator
from containergym.models.linear_press_models import PressModel
from containergym.models.random_walk_models import VectorizedRandomWalkModel


class ContainerEnv(gym.Env):
    """
    Simplified ContainerEnv environment for OpenAI Gym.

    Attributes
    ----------
    max_episode_length: int
        maximum number of steps of a simulation episode
    timestep: int
        length of a simulation step in seconds
    enabled_containers: list
        list of enabled containers. If dictionaries are provided for container parameters,
        the names in this list must correspond to the keys in the parameter dictionaries.
    n_presses : int
        number of enabled presses
    min_starting_volume: float
        minimum volume with which to initialize a container's volume
    max_starting_volume: float
        maximum volume with which to initialize a container's volume
    r_min: float
        negative reward to apply if a container reaches critical volume
    rw_mus: list
        list of mu values per container for the volume increasing random walk
    rw_sigmas: list
        list of sigma values per container for the volume increasing random walk
    max_volumes: Union[dict, list, np.ndarray]
        dict of key=container_id and value=max_volume for each container.
        Alternatively, a list or array can be given if container names are anonymous.
    bale_sizes: Union[dict, list, np.ndarray]
        dict of key=container_id and value=bale_size for each container.
        Alternatively, a list or array can be given if container names are anonymous.
    press_offsets: Union[dict, list, np.ndarray]
        constant time cost of actuating a press, regardless of the number of bales
    press_slopes: Union[dict, list, np.ndarray]
        slopes of the linear functions that determine pressing durations based on number of bales pressed
    reward_params: Union[dict, list]
        dict of key=container_id and a nested dict with keys "peaks", "heights", and "widths" for each container,
        which correspond to the ideal emptying volumes of the corresponding container and associated rewards.
        Alternatively, a list may be given that contains tuples of these values for each container:
        [[(b1_peak1, b1_height1, b1_width1), (b1_peak2, b1_height2, b1_width2)],
        [(b2_peak1, b2_height1, b2_width1), (b2_peak2, b2_height2, b2_width2)]]
        for the case of two containers and two peaks each.
    r_pen: float
        reward given to an agent, if an emptying action is selected while no press is available, or when trying to
        empty an already empty container.
    dict_observation: bool
        flag to set true if dict observations are desired. Otherwise the box observation space is chosen.
    """
    metadata = {"render_modes": ["human", "rgb_array", "none"], "render_fps": 80}

    def __init__(
            self,
            render_mode: str,
            max_episode_length: int = 300,
            timestep: int = 60,
            enabled_containers: list = ["C1-20"],
            n_presses: int = 1,
            min_starting_volume: float = 0,
            max_starting_volume: float = 30,
            r_min: float = -10,
            rw_mus: Union[dict, list, np.ndarray] = {"C1-20": 0.005767754387396311},
            rw_sigmas: Union[dict, list, np.ndarray] = {"C1-20": 0.055559018416836935},
            max_volumes: Union[dict, list, np.ndarray] = {"C1-20": 32},
            bale_sizes: Union[dict, list, np.ndarray] = {"C1-20": 27},
            press_offsets: Union[dict, list, np.ndarray] = {"C1-20": 106.798502},
            press_slopes: Union[dict, list, np.ndarray] = {"C1-20": 264.9},
            reward_params: Union[dict, list] = {
                "C1-20": {"peaks": [26.71], "heights": [1], "widths": [2]}
            },
            r_pen: float = -1e-1,
            dict_observation: bool = True,
            # TODO: New param. determining how press timers are encoded (True: seconds, False: number of timesteps (
            #  integer))
            press_timer_in_sec: bool = False,
    ):
        # Set render mode
        self.render_mode = render_mode

        # Create environment's random number generator
        self.rng = np.random.default_rng()

        self.max_episode_length = max_episode_length
        self.enabled_containers = enabled_containers
        self.n_presses = n_presses
        self.min_starting_volume = min_starting_volume
        self.max_starting_volume = max_starting_volume
        self.r_min = r_min
        self.r_pen = r_pen
        self.timestep = timestep
        self.press_timer_in_sec = press_timer_in_sec
        self.press_model = PressModel(
            enabled_containers=enabled_containers,
            slopes=press_slopes,
            offsets=press_offsets,
        )
        self.reward_evaluator = RewardEvaluator(
            container_params=reward_params, r_pen=r_pen
        )

        # Create RW object
        if type(enabled_containers) == list:
            mus = [rw_mus[container] for container in enabled_containers]
            sigmas = [rw_sigmas[container] for container in enabled_containers]
        elif (
                (type(rw_mus) == list or type(rw_mus) == np.ndarray)
                and (type(rw_sigmas) == list or type(rw_sigmas) == np.ndarray)
                and (type(enabled_containers) == int)
        ):
            mus = rw_mus
            sigmas = rw_sigmas
        else:
            raise ValueError(
                """Could not parse the random walk parameters. 
                They must be of type dict, list, or np.ndarray. 
                Mus and sigmas must be provided in the same format."""
            )

        self.random_walk = VectorizedRandomWalkModel(mus=mus, sigmas=sigmas)
        # Overloading of the constructor based on given types
        # Max Volumes: Vector of critical/maximum volumes for just the enabled containers
        if type(max_volumes) == dict:
            self.max_volumes = np.array(
                [max_volumes[container] for container in enabled_containers]
            )
        elif type(max_volumes) == list:
            self.max_volumes = np.array(max_volumes)
        elif type(max_volumes) == np.ndarray:
            self.max_volumes = max_volumes

        # Bale Sizes: Vector of bale sizes for just the enabled containers
        if type(bale_sizes) == dict:
            self.bale_sizes = np.array(
                [bale_sizes[container] for container in enabled_containers]
            )
        elif type(bale_sizes) == list:
            self.bale_sizes = np.array(bale_sizes)
        elif type(bale_sizes) == np.ndarray:
            self.bale_sizes = bale_sizes

        # Number of containers
        if type(enabled_containers) == list and len(enabled_containers) > 0:
            self.n_containers = len(enabled_containers)
        else:  # Anonymous containers
            self.n_containers = len(max_volumes)
            self.enabled_containers = len(max_volumes)

        if n_presses < 1:
            raise ValueError("Must enable at least one press")

        # Create internal state object
        self.state = State(self.n_containers, self.n_presses)

        self.color_code = self.get_color_code()

        # Create action space based on how many containers exist
        self.action_space = spaces.Discrete(self.n_containers + 1)

        # Create observation space
        self.dict_observation = dict_observation
        if dict_observation:
            self.observation_space = spaces.Dict(
                {
                    "Volumes": spaces.Box(
                        low=-100, high=100, shape=(self.n_containers,)
                    ),
                    "Time presses will be free": spaces.Box(
                        low=0, high=np.inf, shape=(self.n_presses,)
                    ),
                }
            )
        else:
            self.observation_space = spaces.Box(
                low=0, high=np.inf, shape=(self.n_containers + self.n_presses)
            )

        # ---- Rendering state (lazy init in _init_figure)
        self._fig = None
        self._ax1 = self._ax2 = self._ax3 = None
        self._artists = {
            "vol_lines": [],
            "rew_scatter": None,
            "pus_line": None,
        }

        self._cum_reward = 0.0  # Cumul. reward to annotate ax2 with (rendering)
        self._cum_text = None  # Text artist on ax2
        self._cum_gamma = 1.0

        # ---- History buffers (so render() has data)
        self._hist_volumes = None  # Shape (T, n_containers)
        self._hist_rewards = None  # Shape (T,)
        self._hist_actions = None  # Shape (T,)
        self._hist_pus = None  # Shape (T,) number of free PUs
        self._t = 0  # Timestep within the episode
        self._last_rgb_frame = None

    @staticmethod
    def _count_free_pus(obs_dict):
        arr = np.asarray(obs_dict['Time presses will be free'])
        return int(len(arr) - np.count_nonzero(arr))

    def _ensure_hist_arrays(self, episode_len, n_containers):
        # Allocate fixed-size arrays for speed (we’ll fill up to t)
        self._hist_volumes = np.zeros((episode_len + 1, n_containers), dtype=float)  # +1 to log reset volumes
        self._hist_rewards = np.zeros((episode_len,), dtype=float)
        self._hist_actions = np.zeros((episode_len,), dtype=int)
        self._hist_pus = np.zeros((episode_len + 1,), dtype=int)
        self._t = 0

    @classmethod
    def from_json(cls, filepath, render_mode=None):
        """
        Constructs a ContainerEnv object from a JSON file.

        Parameters
        ----------
        cls : type
            The class of the object being created.
        filepath : str
            The filepath of the JSON file to be read.

        Returns
        -------
        ContainerEnv
            An object of the class 'ContainerEnv'.
        """

        with open(filepath, "r") as f:
            data = json.load(f)
            # If a render_mode override is passed, use it
            if render_mode is not None:
                data["RENDER_MODE"] = render_mode
            obj = cls(
                render_mode=data.get("RENDER_MODE", "none"),
                max_episode_length=data.get("MAX_EPISODE_LENGTH", 300),
                timestep=data.get("TIMESTEP", 60),
                enabled_containers=data.get("ENABLED_CONTAINERS", ["C1-20"]),
                n_presses=data.get("N_PRESSES", 1),
                min_starting_volume=data.get("MIN_STARTING_VOLUME", 0),
                max_starting_volume=data.get("MAX_STARTING_VOLUME", 30),
                r_min=data.get("R_MIN", -10),
                rw_mus=data.get("RW_MUS", {"C1-20": 0.005767754387396311}),
                rw_sigmas=data.get("RW_SIGMAS", {"C1-20": 0.055559018416836935}),
                max_volumes=data.get("MAX_VOLUMES", {"C1-20": 32}),
                bale_sizes=data.get("BALE_SIZES", {"C1-20": 27}),
                press_offsets=data.get("PRESS_OFFSETS", {"C1-20": 106.798502}),
                press_slopes=data.get("PRESS_SLOPES", {"C1-20": 264.9}),
                reward_params=data.get(
                    "REWARD_PARAMS",
                    {"C1-20": {"peaks": [26.71], "heights": [1], "widths": [2]}},
                ),
                r_pen=data.get("R_PEN", -1e-1),
                press_timer_in_sec=data.get("PRESS_TIMER_IN_SEC", False)
                # TODO: Add "PRESS_TIMER_IN_SEC" to JSON config files when False
            )
            return obj

    def step(self, action):
        """
        Perform a single step in the environment.

        Parameters
        ----------
        action : int
            The action to be performed.

        Returns
        -------
        tuple
            A tuple of the observation, reward, done flag, and info dictionary.


        Notes
        -----
        This method updates the environment state according to the specified `action`, and returns the resulting observation,
        reward, and done flag, as well as additional information in the `info` dictionary. If `action` is 0, the method does
        nothing and returns the current observation and zero reward. Otherwise, it selects a container to be emptied based on
        the value of `action`, and uses a free press to compress the material in the container. The reward is calculated based on
        whether the emptying was successful, the amount of material that was emptied, and the current state of the press. The
        episode is terminated if any container exceeds its maximum volume or the maximum episode length is reached.

        """
        press_is_free = False  # Used to calculate reward at the end of the step
        emptied_volume = (
            0  # Current volume of the container that should be emptied, also for reward
        )
        container_id = ""  # Name of the container that should be emptied
        container_idx = -1  # Index of the container that should be emptied
        press_idx = 0  # Index of the press that should be used

        # Get number of bales to be pressed
        n_bales = 0
        if action != 0:
            container_idx = (action - 1) % self.n_containers
            container_id = (
                self.enabled_containers[container_idx]
                if type(self.enabled_containers) == list
                else container_idx
            )
            n_bales = floor(
                self.state.volumes[container_idx] / self.bale_sizes[container_idx]
            )
            emptied_volume = self.state.volumes[container_idx]

        # Fill containers now, so that after emptying, all volumes are increased and the emptied container set to 0
        self.state.volumes = self.random_walk.future_volume(
            self.state.volumes, self.timestep
        )

        if action > 0:
            # Choose a free press, if one exists
            free_presses = [
                idx for idx, time in enumerate(self.state.press_times) if time == 0
            ]
            if free_presses:
                press_idx = self.rng.choice(free_presses)  # Uniform random choice

                # Get pressing time
                t_pressing_ends = self.press_model.get_pressing_time(
                    current_time=0,
                    time_prev_pressing_done=self.state.press_times[press_idx],
                    container_idx=container_idx,
                    n_bales=n_bales,
                )

                if t_pressing_ends is not None:
                    # Emptying is possible
                    press_is_free = True  # Used to calculate reward later
                    # Update state
                    self.state.volumes[container_idx] = 0
                    if self.press_timer_in_sec:
                        self.state.press_times[press_idx] = t_pressing_ends
                    else:
                        self.state.press_times[press_idx] = -(
                                    t_pressing_ends // -self.timestep)
            else:
                # Emptying is not possible
                press_is_free = False

        # Decrease time counters, clip values below 0 to 0
        if self.press_timer_in_sec:
            self.state.press_times = np.clip(
                self.state.press_times - self.timestep, a_min=0, a_max=None
            )
        else:
            self.state.press_times = np.clip(
                self.state.press_times - 1, a_min=0, a_max=None
            )

        # Increment episode length
        self.state.episode_length += 1

        # Calculate reward
        current_reward = self.reward_evaluator.reward(
            action, emptied_volume, press_is_free, container_id
        )

        # Check if episode is done. An episode ends if at least one container has exceeded max. vol.
        # or if max. episode length is reached.
        terminated = False
        truncated = False

        if not (self.state.volumes < self.max_volumes).all():
            # At least one container has exceeded max. vol.
            terminated = True
            current_reward = self.r_min  # apply minimum reward

        if self.state.episode_length == self.max_episode_length:
            # Max episode length is reached
            truncated = True

        # Compute cumulated reward (for render())
        self._cum_reward += float(current_reward)  # (undiscounted)
        # If discounted:
        # self._cum_reward += (self._cum_gamma ** self._t) * float(current_reward)

        info = {"press_indices": press_idx}

        if self.dict_observation:
            obs = self.state.to_dict()
        else:
            obs = self.state.to_box()

        # ---- Update histories with data from this step
        # Append volumes AFTER the step
        t = self._t
        if t < self.max_episode_length:
            self._hist_volumes[t + 1, :] = np.asarray(self.state.volumes, dtype=float)
            self._hist_rewards[t] = float(current_reward)
            # Action convention from your code: 0 = no press, 1..C = container index+1
            self._hist_actions[t] = int(action)
            self._hist_pus[t + 1] = self._count_free_pus(obs)
        self._t += 1

        # ---- Render if requested
        if self.render_mode == "human":
            self.render()
        elif self.render_mode == "rgb_array":
            self._last_rgb_frame = self._render_rgb_array()

        return obs, current_reward, terminated, truncated, info

    def close(self):
        if self._fig is not None:
            plt.close(self._fig)
            self._fig = self._ax1 = self._ax2 = self._ax3 = None
            self._artists = {"vol_lines": [], "rew_scatter": None, "pus_line": None}
        self._last_rgb_frame = None
        super().close()

    def reset(self, seed=None, options=None):
        """
        Resets the environment to its initial state.

        Returns
        -------
        dict
            A dictionary containing the initial observation of the environment.
        """
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        # np.random.seed(seed)
        self.rng = np.random.default_rng(seed=seed)
        self.random_walk.rng = np.random.default_rng(seed=seed)

        self.state = State(self.n_containers, self.n_presses)
        self.state.reset(self.min_starting_volume, self.max_starting_volume, seed=seed)

        # Prepare histories
        nC = len(self.enabled_containers)
        self._ensure_hist_arrays(self.max_episode_length, nC)
        self._hist_volumes[0, :] = np.asarray(self.state.volumes, dtype=float)
        self._hist_pus[0] = self._count_free_pus(self.state.to_dict())

        # Optionally draw the first frame
        if self.render_mode == "human":
            self.render()
        elif self.render_mode == "rgb_array":
            self._last_rgb_frame = self._render_rgb_array()

        self._cum_reward = 0.0

        return self.state.to_dict(), {}

    def render(self):
        if self.render_mode in (None, "none"):
            return None
        if self._fig is None:
            self._init_figure()

        # Update artists with latest data
        self._update_artists()

        if self.render_mode == "human":
            self._fig.canvas.draw()
            self._fig.canvas.flush_events()
            # Small pause to let GUI event loop process events
            plt.pause(1.0 / max(60, self.metadata.get("render_fps", 80)))
            return None

        if self.render_mode == "rgb_array":
            return self._render_rgb_array()

        return None

    def _init_figure(self):
        plt.ion()
        self._fig = plt.figure(figsize=(15, 9))
        self._ax1 = self._fig.add_subplot(3, 1, 1)
        self._ax2 = self._fig.add_subplot(3, 1, 2)
        self._ax3 = self._fig.add_subplot(3, 1, 3)

        # ----- ax1: volumes (one line per container, colored by env.color_code)
        self._ax1.set_title("Rollout on ContainerGym")
        self._ax1.set_ylabel("Volume")
        self._ax1.set_xlim(0, self.max_episode_length)
        self._ax1.set_ylim(0, float(np.max(self.max_volumes)))
        self._ax1.grid(True, which="major", axis="both")

        nC = len(self.enabled_containers)
        self._artists["vol_lines"] = []
        # Pre-create a line per container; we’ll set data later
        for cname in self.enabled_containers:
            (line,) = self._ax1.plot([], [], lw=2, label=cname,
                                     # same colors you used before:
                                     c=self.color_code[cname])
            self._artists["vol_lines"].append(line)
        # Optional legend (comment out if it clutters)
        self._ax1.legend(loc="upper right")

        # ----- ax2: reward scatter (colored by action container)
        self._cum_text = self._ax2.text(
            0.98, 0.98, "Cumul. reward: 0.00",
            transform=self._ax2.transAxes,
            ha="right", va="top",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.2", fc="w", alpha=0.6)
        )
        self._ax2.set_ylabel("Reward")
        self._ax2.set_xlim(0, self.max_episode_length)
        self._ax2.set_ylim(self.r_pen, 1.0)
        self._ax2.grid(True, which="major", axis="both")
        # Empty scatter; we’ll fill offsets + colors in _update_artists
        self._artists["rew_scatter"] = self._ax2.scatter([], [], s=60)

        # ----- ax3: available PUs (integer y-ticks)
        from matplotlib.ticker import MaxNLocator
        self._ax3.set_xlabel("Timestep")
        self._ax3.set_ylabel("Available PUs")
        self._ax3.set_xlim(0, self.max_episode_length)
        # ymax is number of presses
        n_presses = len(self.state.press_times)
        self._ax3.set_ylim(0, n_presses)
        self._ax3.yaxis.set_major_locator(MaxNLocator(integer=True))
        self._ax3.grid(True, which="major", axis="both")
        (pus_line,) = self._ax3.plot([], [], lw=2)
        self._artists["pus_line"] = pus_line

        self._fig.tight_layout()
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

    def _update_artists(self):
        t = self._t
        nC = len(self.enabled_containers)

        # x-axes
        x_vol = np.arange(min(t + 1, self._hist_volumes.shape[0]))  # Volumes logged from 0..t
        x_pts = np.arange(min(t, self._hist_rewards.shape[0]))  # Rewards/actions per step 0..t-1

        # ---- ax1: volumes
        if x_vol.size > 0:
            for i in range(nC):
                y = self._hist_volumes[:x_vol.size, i]
                self._artists["vol_lines"][i].set_data(x_vol, y)

        # ---- ax2: reward scatter (only where action != 0)
        if x_pts.size > 0:
            actions = self._hist_actions[:x_pts.size]
            mask = actions != 0
            xs = x_pts[mask]
            ys = self._hist_rewards[:x_pts.size][mask]
            if xs.size == 0:
                offsets = np.empty((0, 2))
                colors = np.empty((0, 4))
            else:
                # Color by container name mapped from action-1
                cont_names = np.array(self.enabled_containers, dtype=object)
                chosen = cont_names[actions[mask] - 1]
                colors = np.array([self.color_code[name] for name in chosen], dtype=object)
                offsets = np.column_stack([xs, ys])

            scat = self._artists["rew_scatter"]
            scat.set_offsets(offsets)
            # If colors are hex/tuples, this will work:
            if offsets.shape[0] > 0:
                scat.set_color(colors)
            else:
                # clear any prior points
                scat.set_offsets(np.empty((0, 2)))

        # ---- ax3: PUs line
        if x_vol.size > 0:
            y_pus = self._hist_pus[:x_vol.size]
            self._artists["pus_line"].set_data(np.arange(x_vol.size), y_pus)

        # Annotate cumulative reward
        if self._cum_text is not None:
            self._cum_text.set_text(f"Cumul. reward: {self._cum_reward:.2f}")

    def _render_rgb_array(self):
        # Ensure figure is up to date
        self._fig.canvas.draw()
        w, h = self._fig.canvas.get_width_height()
        buf = np.frombuffer(self._fig.canvas.tostring_rgb(), dtype=np.uint8)
        return buf.reshape(h, w, 3)

    def get_color_code(self):
        """
        Returns a dictionary with color codes for each container in the environment.

        Returns
        -------
        dict
            A dictionary with keys corresponding to container names and values corresponding to color codes in
            hexadecimal format.

        Notes
        -----
        The user should make sure to define a color for each container contained in the environment.
        """
        color_code = {
            "C1-10": "#872657",  # raspberry
            "C1-20": "#0000FF",  # blue
            "C1-30": "#FFA500",  # orange
            "C1-40": "#008000",  # green
            "C1-50": "#B0E0E6",  # powderblue
            "C1-60": "#FF00FF",  # fuchsia
            "C1-70": "#800080",  # purple
            "C1-80": "#FF4500",  # orangered
            "C2-10": "#DB7093",  # palevioletred
            "C2-20": "#FF8C69",  # salmon1
            "C2-40": "#27408B",  # royalblue4
            "C2-50": "#54FF9F",  # seagreen1
            "C2-60": "#FF3E96",  # violet
            "C2-70": "#FFD700",  # gold1
            "C2-80": "#7FFF00",  # chartreuse1
            "C2-90": "#D2691E",  # chocolate
        }
        return color_code


class State:
    """
    A class representing the state of the Presses environment.

    Parameters
    ----------
    enabled_containers : list or int
        List of enabled containers or number of enabled containers
    n_presses : int
        Number of presses

    Attributes
    ----------
    episode_length : int
        Length of the current episode
    volumes : numpy.ndarray
        Volumes of each container
    press_times : numpy.ndarray
        Press times for each press

    Methods
    -------
    reset(min_volumes, max_volumes)
        Reset volumes to random values between min_volumes and max_volumes
    to_dict()
        Convert the class into a dictionary
    to_box()
        Convert the class into a box-vector

    """

    def __init__(self, enabled_containers, n_presses):
        """
        Initializes the State object.

        Parameters
        ----------
        enabled_containers : list or int
            List of enabled containers or number of enabled containers
        n_presses : int
            Number of presses
        """
        # Create state's random number generator
        self.rng = np.random.default_rng()

        self.episode_length = 0
        if type(enabled_containers) == list:
            self.volumes = np.zeros(len(enabled_containers))
        elif type(enabled_containers) == int:
            self.volumes = np.zeros(enabled_containers)
        else:
            raise ValueError("enabled_containers must be of type list or int")
        self.press_times = np.zeros(n_presses)

    def reset(self, min_volumes, max_volumes, seed=None):
        """
        Resets the volumes of each container to random values within the given range.

        Parameters
        ----------
        min_volumes : float
            Minimum volume of each container
        max_volumes : float
            Maximum volume of each container
        seed : int
            Seed for the random number generator
        """
        self.rng = np.random.default_rng(seed=seed)
        self.volumes = self.rng.uniform(
            min_volumes, max_volumes, size=len(self.volumes)
        )

    def to_dict(self):
        """
        Converts the class into a dictionary.

        Returns
        -------
        dict
            A dictionary with the volumes and press times
        """
        return {"Volumes": self.volumes, "Time presses will be free": self.press_times}

    def to_box(self):
        """
        Converts the class into a box-vector.

        Returns
        -------
        numpy.ndarray
            A box-vector with the volumes and press times
        """
        return np.concatenate(self.volumes, self.press_times)
