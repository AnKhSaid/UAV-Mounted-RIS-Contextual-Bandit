import gymnasium as gym
from gymnasium import spaces
import numpy as np


# ===================================================================
# QoS per-draw instrumentation helpers
# ===================================================================
def jain_index(rates: np.ndarray) -> float:
    s = float(np.sum(rates))
    if s <= 1e-12:
        return 1.0 / len(rates)
    return s * s / (len(rates) * float(np.sum(rates ** 2)))


def summarize_rates(rate_samples: np.ndarray, r_min: float) -> dict:
    """Summarize per-draw rates without hiding outages behind averaging."""
    samples = np.asarray(rate_samples, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples[None, :]
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError("rate_samples must have shape (draws, users)")
    deficits = np.maximum(0.0, float(r_min) - samples)
    return {
        "rates": samples.mean(axis=0).astype(np.float32),
        "min_rate": float(np.mean(np.min(samples, axis=1))),
        "jain": float(np.mean([jain_index(row) for row in samples])),
        "qos_violation": float(np.mean(np.sum(deficits, axis=1))),
        "qos_satisfied": float(np.mean(np.all(samples >= r_min, axis=1))),
    }


class UAVRISEnv(gym.Env):
    """UAV-RIS downlink environment with the shipped algorithm built in.

    - QoS penalty reward: R = sum_k r_k - lam * sum_k max(0, r_min - r_k)
    - PDA hardware model (Abeywickrama et al.) applied to the TRUE physics
      only: a commanded unit-modulus reflection e^{j theta_n} physically
      reflects as beta(theta_n) e^{j theta_n}. Enabled with "pda": true.
    - Structured action = [knob a, 2N RIS] (the rzfs map): RZF directions
      (Heff^H Heff + alpha I)^-1 Heff^H on the ESTIMATED cascaded channel,
      alpha = tr/M * 10^{2.5(a-1)}, normalized columns, plus an
      interference-aware safe-surplus power layer (L = I - C two-RHS solve,
      gamma = 2^r_min - 1) with explicit fallbacks in info["power_status"].
    - Contextual-bandit step: one channel realization per step, QoS metrics
      in info. (Decision-time robustness lives in refine.py's SAA draws,
      n_saa; the env itself never averages.)
    """
    metadata = {"render_modes": []}

    HEAD_EXTRA = 0   # the action is exactly the 2N RIS phase pairs
    USER_DIMS = 0    # per-user action components

    def __init__(self, **env_parameters):
        super().__init__()
        self.__dict__.update(env_parameters)

        # Parameter mapping
        self.p_max = self.P_max
        self.k_factor_1 = self.K_factor_1
        self.k_factor_2 = self.K_factor_2
        self.alpha_1 = self.alpha_1
        self.alpha_2 = self.alpha_2
        self.eta_nlos = self.eta_NLoS
        self.kappa_2 = self.kappa_2
        self.sigma_jitt_deg = self.sigma_jitt_deg
        self.cascaded_error_rho = self.cascaded_error_rho
        self.p_bs = self.p_BS
        self.q_uav = self.q_UAV
        self.dist_norm_factor = env_parameters.get('distance_normalization_factor', 100.0)

        # QoS / PDA parameters
        self.r_min = float(env_parameters.get('r_min', 1.0))
        self.lam = float(env_parameters.get('lam', 5.0))
        self.pda = bool(env_parameters.get('pda', False))
        self.pda_known = bool(env_parameters.get('pda_known', False))
        self.pda_beta_min = float(env_parameters.get('pda_beta_min', 0.2))
        self.pda_alpha = float(env_parameters.get('pda_alpha', 1.6))
        self.pda_phi = float(env_parameters.get('pda_phi_frac', 0.43)) * np.pi

        # Parameter validation (invalid values previously propagated to NaN
        # rewards instead of failing fast)
        if not 0.0 <= float(self.cascaded_error_rho) <= 1.0:
            raise ValueError("cascaded_error_rho must be in [0, 1]")
        if float(self.sigma_jitt_deg) < 0.0:
            raise ValueError("sigma_jitt_deg must be non-negative")
        if self.r_min <= 0.0:
            raise ValueError("r_min must be positive")
        if self.lam < 0.0:
            raise ValueError("lam must be non-negative")
        if not 0.0 < self.pda_beta_min <= 1.0:
            raise ValueError("pda_beta_min must be in (0, 1]")
        if self.pda_alpha <= 0.0:
            raise ValueError("pda_alpha must be positive")

        # Train-through-refinement (0 = off, original one-shot behavior):
        # when T > 0, every decision is [action -> map -> T-step refiner on
        # the estimated channel -> reward], so the policy is trained to
        # produce refinable starts and the deployed method is policy +
        # fixed short refiner.
        self.train_refine_T = int(env_parameters.get('train_refine_T', 0))
        self.train_refine_inner = int(env_parameters.get('train_refine_inner', 4))
        self.train_refine_lr = float(env_parameters.get('train_refine_lr', 0.25))
        if self.train_refine_T < 0:
            raise ValueError("train_refine_T must be non-negative")

        # Dimensions and Types
        self.M = self.BS_antennas
        self.N = self.RIS_elements
        self.K = self.num_users
        self.dtype_real = np.float32
        self.dtype_complex = np.complex64

        # Physics Constants
        self.uav_jitter_std_rad = self.dtype_real(np.deg2rad(self.sigma_jitt_deg))
        c = 3e8
        self.lambda_c = c / self.carrier_frequency
        self.k0_wavenumber = self.dtype_real(2 * np.pi / self.lambda_c)
        self.awgn_power_watts = self.dtype_real(10**(self.awgn_power_dbw / 10))

        # Rician K-Factors
        self.k_term_los_1 = self.dtype_real(np.sqrt(self.k_factor_1 / (self.k_factor_1 + 1)))
        self.k_term_nlos_1 = self.dtype_real(np.sqrt(1 / (self.k_factor_1 + 1)))
        self.k_term_los_2 = self.dtype_real(np.sqrt(self.k_factor_2 / (self.k_factor_2 + 1)))
        self.k_term_nlos_2 = self.dtype_real(np.sqrt(1 / (self.k_factor_2 + 1)))

        # Antenna and RIS Geometry
        d_bs = self.bs_antenna_spacing * self.lambda_c
        self.bs_ant_pos = np.zeros((self.M, 3), dtype=self.dtype_real)
        self.bs_ant_pos[:, 2] = np.arange(self.M, dtype=self.dtype_real) * d_bs
        self.bs_ant_pos -= self.bs_ant_pos.mean(axis=0)

        d_ris = self.ris_element_spacing * self.lambda_c
        self.ris_elem_pos = np.zeros((self.N, 3), dtype=self.dtype_real)
        ris_elements_per_side = int(np.sqrt(self.N))
        if ris_elements_per_side**2 != self.N:
            raise ValueError(f"RIS_elements (N={self.N}) must be a perfect square.")

        indices = np.arange(self.N, dtype=np.int32)
        self.ris_elem_pos[:, 0] = (indices % ris_elements_per_side) * d_ris
        self.ris_elem_pos[:, 1] = (indices // ris_elements_per_side) * d_ris
        self.ris_elem_pos = self.ris_elem_pos.astype(self.dtype_real, copy=False)
        self.ris_elem_pos -= self.ris_elem_pos.mean(axis=0)

        # Space Definitions: structured action = [knob a, 2N RIS]
        self.action_dim = self.HEAD_EXTRA + self.USER_DIMS * self.K + 2 * self.N
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=self.dtype_real)

        channel_obs_dim = 2 * (self.N * self.M + self.N * self.K)
        obs_dim = channel_obs_dim + self.K
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=self.dtype_real)

        # Buffers
        self.h_cascaded_true_buffer = np.empty((self.K, self.N, self.M), dtype=self.dtype_complex)
        self.cascaded_error_buffer = np.empty((self.K, self.N, self.M), dtype=self.dtype_complex)

        self._cached_observation = None
        self._Hc_est = None
        self._rates_accum = []

    def _get_obs(self):
        h1_rician_est = self.k_term_los_1 * self.h1_los_est + self.k_term_nlos_1 * self.h1_nlos_est
        h2_rician_est = self.k_term_los_2 * self.h2_los_est + self.k_term_nlos_2 * self.h2_nlos_est

        h1_channel_est = self.sqrt_path_loss_1 * h1_rician_est
        h2_channel_est = self.sqrt_path_loss_2_vec[np.newaxis, :] * h2_rician_est

        norms_1 = np.linalg.norm(h1_channel_est, axis=1, keepdims=True).astype(self.dtype_real)
        h1_normalized = h1_channel_est / norms_1

        norms_2 = np.linalg.norm(h2_channel_est, axis=1, keepdims=True).astype(self.dtype_real)
        h2_normalized = h2_channel_est / norms_2

        h1_obs_flat = np.concatenate([h1_normalized.real.flatten(), h1_normalized.imag.flatten()])
        h2_obs_flat = np.concatenate([h2_normalized.real.flatten(), h2_normalized.imag.flatten()])
        channel_obs = np.concatenate([h1_obs_flat, h2_obs_flat])

        distances_obs_normalized = self.dists_ris_to_users / self.dist_norm_factor
        final_obs = np.concatenate([distances_obs_normalized, channel_obs])

        return final_obs.astype(self.dtype_real)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        user_loc_indices = self.np_random.choice(len(self.possible_user_locations), size=self.K, replace=False)
        self.user_positions = np.asarray(self.possible_user_locations, dtype=self.dtype_real)[user_loc_indices]

        self._calculate_large_scale_components()
        self._generate_estimated_small_scale_channels()
        self._cached_observation = self._get_obs()
        self._Hc_est = None

        return self._cached_observation, {}

    def step(self, action):
        self._rates_accum = []
        bf_matrix_g, ris_phases = self._parse_action(np.asarray(action, dtype=np.float64))

        if self.train_refine_T > 0:
            from refine import refine, _curve
            bmin, alpha, phi = _curve(self, self.pda_known)
            th0 = np.angle(np.asarray(ris_phases, np.complex128))
            Hc = self._estimated_cascaded().astype(np.complex128)
            G, th = refine(Hc[None], th0, np.asarray(bf_matrix_g, np.complex128),
                           float(self.awgn_power_watts), self.lam, self.r_min,
                           self.train_refine_T, self.train_refine_inner,
                           self.train_refine_lr, bmin, alpha, phi,
                           p_max=float(self.p_max))
            bf_matrix_g = G.astype(self.dtype_complex)
            ris_phases = np.exp(1j * th).astype(self.dtype_complex)

        next_observation = self._cached_observation

        results = self._calculate_robust_reward(bf_matrix_g, ris_phases)
        # float32 -> Python float is value-exact; Gymnasium's API contract
        # requires a Python float reward (pinned rows unaffected: rounding
        # already happened at the dtype_real cast)
        reward = float(results["reward"])

        info = {
            'sumrate': float(results["sum_rate"])
        }
        info.update(summarize_rates(self._rates_accum, self.r_min))
        if hasattr(self, "_power_status"):
            info["power_status"] = self._power_status

        return next_observation, reward, False, False, info

    def _calculate_steering_vector(self, element_positions, direction_vector):
        """Calculates the steering vector for given positions and directions."""
        proj = element_positions @ direction_vector.T
        return np.exp(-1j * self.k0_wavenumber * proj).astype(self.dtype_complex)

    def _calculate_large_scale_components(self):
        """Calculates distances, path loss, and LoS unit vectors."""
        vec_bs_to_ris = np.array(self.q_uav, dtype=self.dtype_real) - np.array(self.p_bs, dtype=self.dtype_real)
        self.dist_bs_to_ris = self.dtype_real(np.linalg.norm(vec_bs_to_ris))
        self.unit_vec_bs_to_ris = vec_bs_to_ris / self.dist_bs_to_ris

        elevation_arg = (self.q_uav[2] - self.p_bs[2]) / self.dist_bs_to_ris
        elevation_deg = np.rad2deg(np.arcsin(elevation_arg))
        prob_los_1 = 1 / (1 + self.urban_a * np.exp(-self.urban_b * (elevation_deg - self.urban_a)))

        path_loss_1 = (prob_los_1 + (1 - prob_los_1) * self.eta_nlos) * (self.dist_bs_to_ris**(-self.alpha_1))
        self.sqrt_path_loss_1 = self.dtype_real(np.sqrt(path_loss_1))

        vecs_ris_to_users = self.user_positions - np.array(self.q_uav, dtype=self.dtype_real)
        self.dists_ris_to_users = np.linalg.norm(vecs_ris_to_users, axis=1).astype(self.dtype_real)
        self.unit_vecs_ris_to_users = vecs_ris_to_users / self.dists_ris_to_users[:, np.newaxis]

        path_loss_2 = self.kappa_2 * (self.dists_ris_to_users**(-self.alpha_2))
        self.sqrt_path_loss_2_vec = self.dtype_real(np.sqrt(path_loss_2))

    def _generate_estimated_small_scale_channels(self):
        """Generates the estimated LoS and NLoS channel components."""
        a_ris_rx_los = self._calculate_steering_vector(self.ris_elem_pos, self.unit_vec_bs_to_ris).flatten()
        self.a_bs_tx_los_nominal = self._calculate_steering_vector(self.bs_ant_pos, self.unit_vec_bs_to_ris).flatten()

        self.h1_los_est = np.outer(a_ris_rx_los, self.a_bs_tx_los_nominal.conj())
        self.h2_los_est = self._calculate_steering_vector(self.ris_elem_pos, self.unit_vecs_ris_to_users)

        sqrt_2 = self.dtype_real(np.sqrt(2.0))
        self.h1_nlos_est = (self.np_random.standard_normal(size=(self.N, self.M), dtype=self.dtype_real) +
                            1j * self.np_random.standard_normal(size=(self.N, self.M), dtype=self.dtype_real)
                           ).astype(self.dtype_complex) / sqrt_2

        self.h2_nlos_est = (self.np_random.standard_normal(size=(self.N, self.K), dtype=self.dtype_real) +
                            1j * self.np_random.standard_normal(size=(self.N, self.K), dtype=self.dtype_real)
                           ).astype(self.dtype_complex) / sqrt_2

    def _apply_jitter(self):
        """Applies a random rotation to the RIS and calculates new LoS channels."""
        roll, pitch, yaw = self.np_random.normal(0, self.uav_jitter_std_rad, 3)

        c_r, s_r = np.cos(roll), np.sin(roll)
        c_p, s_p = np.cos(pitch), np.sin(pitch)
        c_y, s_y = np.cos(yaw), np.sin(yaw)

        rot_x = np.array([[1,0,0],[0,c_r,-s_r],[0,s_r,c_r]], dtype=self.dtype_real)
        rot_y = np.array([[c_p,0,s_p],[0,1,0],[-s_p,0,c_p]], dtype=self.dtype_real)
        rot_z = np.array([[c_y,-s_y,0],[s_y,c_y,0],[0,0,1]], dtype=self.dtype_real)

        rotation_matrix = rot_z @ rot_y @ rot_x
        rotated_ris_elem_pos = self.ris_elem_pos @ rotation_matrix.T

        a_ris_rx_los_true = self._calculate_steering_vector(rotated_ris_elem_pos, self.unit_vec_bs_to_ris).flatten()
        a_bs_tx_los_true = self.a_bs_tx_los_nominal

        h1_los_true_sample = np.outer(a_ris_rx_los_true, a_bs_tx_los_true.conj())
        h2_los_true_sample = self._calculate_steering_vector(rotated_ris_elem_pos, self.unit_vecs_ris_to_users)

        return h1_los_true_sample, h2_los_true_sample

    # ---------------- estimated cascaded channel cache ----------------
    def _estimated_cascaded(self):
        if self._Hc_est is None:
            h1 = (self.k_term_los_1 * self.h1_los_est +
                  self.k_term_nlos_1 * self.h1_nlos_est)
            h2 = (self.k_term_los_2 * self.h2_los_est +
                  self.k_term_nlos_2 * self.h2_nlos_est)
            h1 = self.sqrt_path_loss_1 * h1
            h2 = self.sqrt_path_loss_2_vec[np.newaxis, :] * h2
            self._Hc_est = (h1[None, :, :] *
                            h2.T.conj()[:, :, None]).astype(np.complex128)
        return self._Hc_est

    # ---------------- PDA hardware model (true physics only) ----------------
    def _hw_ris(self, ris_phases):
        """beta(theta) * e^{j theta}: what the commanded phases physically do."""
        if not self.pda:
            return ris_phases
        th = np.angle(ris_phases)
        beta = ((1.0 - self.pda_beta_min) *
                ((np.sin(th - self.pda_phi) + 1.0) / 2.0) ** self.pda_alpha +
                self.pda_beta_min)
        return (beta * np.exp(1j * th)).astype(self.dtype_complex)

    def _calculate_robust_reward(self, bf_matrix_g, ris_phases):
        """Calculates the reward applying the PDA hardware model, channel estimation
        errors and UAV jitter (one channel realization per step)."""
        sqrt_rho_term = self.dtype_real(np.sqrt(1 - self.cascaded_error_rho**2))
        ris_phase_matrix = np.diag(self._hw_ris(ris_phases))

        path_loss_1_val = float(self.sqrt_path_loss_1**2)
        path_loss_2_vec = (self.sqrt_path_loss_2_vec**2).astype(self.dtype_real)
        error_variance_k = (path_loss_1_val * path_loss_2_vec)[:, None, None]
        error_std_dev = np.sqrt(error_variance_k / 2.0).astype(self.dtype_real)

        if self.uav_jitter_std_rad > 0:
            h1_los_true_sample, h2_los_true_sample = self._apply_jitter()
        else:
            h1_los_true_sample, h2_los_true_sample = self.h1_los_est, self.h2_los_est

        h1_jitt_rician = self.k_term_los_1 * h1_los_true_sample + self.k_term_nlos_1 * self.h1_nlos_est
        h2_jitt_rician = self.k_term_los_2 * h2_los_true_sample + self.k_term_nlos_2 * self.h2_nlos_est

        h1_jitt_channel = self.sqrt_path_loss_1 * h1_jitt_rician
        h2_jitt_channel = self.sqrt_path_loss_2_vec[np.newaxis, :] * h2_jitt_rician

        h_cascaded_jitt_true = h1_jitt_channel[None, :, :] * h2_jitt_channel.T.conj()[:, :, None]

        self.cascaded_error_buffer.real = error_std_dev * self.np_random.standard_normal(
            size=(self.K, self.N, self.M), dtype=self.dtype_real)
        self.cascaded_error_buffer.imag = error_std_dev * self.np_random.standard_normal(
            size=(self.K, self.N, self.M), dtype=self.dtype_real)

        np.multiply(self.cascaded_error_rho, h_cascaded_jitt_true, out=self.h_cascaded_true_buffer)
        self.h_cascaded_true_buffer += sqrt_rho_term * self.cascaded_error_buffer

        stats = self._calculate_sum_rate(bf_matrix_g, ris_phase_matrix,
                                         H_cascaded_channel=self.h_cascaded_true_buffer)

        # dtype_real is the env's scalar-stats dtype; pinned reference rows
        # depend on this rounding
        return {
            "reward": self.dtype_real(stats["reward"]),
            "sum_rate": self.dtype_real(stats["sum_rate"]),
        }

    # ---------------- penalty reward + instrumentation ----------------
    def _shape_reward(self, rates, sum_rate):
        deficit = np.maximum(0.0, self.r_min - rates)
        return sum_rate - self.lam * float(np.sum(deficit))

    def _calculate_sum_rate(self, bf_matrix_g, ris_phase_matrix, H_cascaded_channel):
        """Calculates per-user rates and the QoS penalty reward for a given set of channels and actions."""
        effective_channel_matrix = np.einsum('knm,nn,mj->kj',
                                             H_cascaded_channel,
                                             ris_phase_matrix,
                                             bf_matrix_g,
                                             dtype=self.dtype_complex)

        signal_power = np.abs(np.diag(effective_channel_matrix))**2
        total_received_power = np.sum(np.abs(effective_channel_matrix)**2, axis=1, dtype=self.dtype_real)
        interference_power = total_received_power - signal_power

        sinr = signal_power / (interference_power + self.awgn_power_watts)
        rates = (np.log1p(sinr) / self.dtype_real(np.log(2.0))).astype(np.float64)
        sum_rate = float(np.sum(rates))
        self._rates_accum.append(rates)

        stats = {
            "reward": self._shape_reward(rates, sum_rate),
            "sum_rate": sum_rate
        }
        return stats

    # ---------------- structured action map (RZF + safe surplus) ----------------
    def _ris_from(self, ris):
        ris2 = ris.reshape(self.N, 2)
        norms = np.linalg.norm(ris2, axis=1, keepdims=True)
        zero = norms == 0.0
        ris2 = ris2 / np.maximum(norms, 1e-8)
        ris2[zero[:, 0]] = (1.0, 0.0)
        return (ris2[:, 0] + 1j * ris2[:, 1]).astype(np.complex128)

    def _directions(self, Heff):
        gram = Heff.conj().T @ Heff                      # (M, M)
        tr = max(float(np.real(np.trace(gram))) / self.M, 1e-30)
        # Textbook MMSE loading, clamped to a numerically safe range (five
        # decades below the mean per-antenna channel gain, up to that gain).
        alpha = min(max(self.K * float(self.awgn_power_watts)
                        / float(self.p_max), tr * 1e-5), tr)
        B = np.linalg.solve(gram + alpha * np.eye(self.M), Heff.conj().T)
        return B / np.maximum(np.linalg.norm(B, axis=0, keepdims=True), 1e-18)

    def _heff(self, v):
        Hc_est = self._estimated_cascaded()
        v_plan = self._hw_ris(v).astype(np.complex128) if self.pda_known else v
        return np.einsum('knm,n->km', Hc_est, v_plan)

    def _parse_action(self, action):
        ris = action[self.HEAD_EXTRA:]
        priorities = np.full(self.K, 1.0 / self.K)

        v = self._ris_from(ris)
        Heff = self._heff(v)
        B = self._directions(Heff)
        gains = np.abs(Heff @ B) ** 2
        desired = np.maximum(np.diag(gains).copy(), 1e-30)
        gamma = 2.0 ** self.r_min - 1.0
        coupling = gamma * gains / desired[:, None]
        np.fill_diagonal(coupling, 0.0)
        system = np.eye(self.K) - coupling
        noise_floor = gamma * float(self.awgn_power_watts) / desired

        try:
            p_floor, safe_direction = np.linalg.solve(
                system, np.column_stack([noise_floor, priorities])).T
        except np.linalg.LinAlgError:
            p_floor = np.full(self.K, -1.0)
            safe_direction = np.full(self.K, -1.0)

        valid = (np.all(np.isfinite(p_floor)) and np.all(p_floor >= -1e-12) and
                 np.all(np.isfinite(safe_direction)) and
                 np.all(safe_direction > 0.0))
        if valid:
            p_floor = np.maximum(p_floor, 0.0)
        total_floor = float(np.sum(p_floor)) if valid else np.inf
        if valid and total_floor <= self.p_max:
            surplus = self.p_max - total_floor
            p = p_floor + surplus * safe_direction / np.sum(safe_direction)
            self._power_status = "qos_feasible"
        elif valid:
            p = p_floor * (self.p_max / total_floor)
            self._power_status = "power_infeasible"
        else:
            p = np.full(self.K, self.p_max / self.K)
            self._power_status = "interference_infeasible"

        G = (B * np.sqrt(p)[np.newaxis, :]).astype(self.dtype_complex)
        return G, v.astype(self.dtype_complex)
