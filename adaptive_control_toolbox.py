import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from typing import Callable, Union, Optional, Tuple, List, Dict, Any

# ============================================================================
# 1. SIGNALS
# ============================================================================
class Signal(ABC):
    @abstractmethod
    def __call__(self, t: Union[float, np.ndarray]) -> np.ndarray: pass

class ConstantSignal(Signal):
    def __init__(self, value: Union[float, np.ndarray]):
        self.value = np.atleast_1d(value)
    def __call__(self, t: Union[float, np.ndarray]) -> np.ndarray: 
        if isinstance(t, np.ndarray):
            return np.tile(self.value, len(t))
        return self.value

class SineSignal(Signal):
    def __init__(self, amplitude: float, frequency: float, phase: float = 0.0, bias: float = 0.0):
        self.a, self.w, self.phi, self.b = amplitude, frequency, phase, bias
    def __call__(self, t: Union[float, np.ndarray]) -> np.ndarray:
        return np.atleast_1d(self.a * np.sin(self.w * t + self.phi) + self.b)

# ============================================================================
# 2. DYNAMICAL SYSTEMS
# ============================================================================
class System(ABC):
    def __init__(self, nx: int, nu: int, ny: int):
        self.nx, self.nu, self.ny = nx, nu, ny

    @abstractmethod
    def dynamics(self, t: float, x: np.ndarray, u: np.ndarray, d: Optional[np.ndarray] = None) -> np.ndarray: pass
    @abstractmethod
    def output(self, t: float, x: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray: pass

class LinearSystem(System):
    """ LTI or LTV System: dx/dt = A(t)x + B(t)u + d, y = C(t)x + D(t)u """
    def __init__(self, A: Union[np.ndarray, Callable], B: Union[np.ndarray, Callable], 
                 C: Union[np.ndarray, Callable], D: Optional[Union[np.ndarray, Callable]] = None):
        self._A, self._B, self._C = A, B, C
        self._D = D if D is not None else lambda t: np.zeros((self._eval(C, 0).shape[0], self._eval(B, 0).shape[1]))
        A0, B0, C0 = self._eval(A, 0), self._eval(B, 0), self._eval(C, 0)
        super().__init__(nx=A0.shape[0], nu=B0.shape[1], ny=C0.shape[0])

    def _eval(self, mat, t): return np.atleast_2d(mat(t) if callable(mat) else mat)

    def dynamics(self, t, x, u, d=None):
        dx = self._eval(self._A, t) @ x + self._eval(self._B, t) @ u
        return dx + d if d is not None else dx

    def output(self, t, x, u=None):
        u_val = u if u is not None else np.zeros(self.nu)
        return self._eval(self._C, t) @ x + self._eval(self._D, t) @ u_val

class LTISystem(System):
    def __init__(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, D: Optional[np.ndarray] = None):
        self.A = np.atleast_2d(A)
        self.B = np.atleast_2d(B)
        self.C = np.atleast_2d(C)
        self.D = np.atleast_2d(D) if D is not None else np.zeros((self.C.shape[0], self.B.shape[1]))
        super().__init__(nx=self.A.shape[0], nu=self.B.shape[1], ny=self.C.shape[0])

    def dynamics(self, t: float, x: np.ndarray, u: np.ndarray, d: Optional[np.ndarray] = None) -> np.ndarray:
        dx = self.A @ x + self.B @ u
        return dx + d if d is not None else dx

    def output(self, t: float, x: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        u_val = u if u is not None else np.zeros(self.nu)
        return self.C @ x + self.D @ u_val

class NonlinearSystem(System):
    def __init__(self, nx: int, nu: int, ny: int, dynamics_func: Callable, output_func: Callable):
        super().__init__(nx, nu, ny)
        self.f, self.h = dynamics_func, output_func

    def dynamics(self, t, x, u, d=None): return np.atleast_1d(self.f(t, x, u, d))
    def output(self, t, x, u=None): return np.atleast_1d(self.h(t, x, u if u is not None else np.zeros(self.nu)))

class ParameterizedPlant(System):
    def __init__(self, plant: LTISystem, k_coeffs: np.ndarray):
        self.plant = plant
        self.n = plant.nx
        
        self.A0 = np.zeros((self.n, self.n))
        for i in range(self.n - 1):
            self.A0[i, i+1] = 1

        self.A0[:, 0] = -np.asarray(k_coeffs)[::-1] 
        
        nx_total = self.n + 2 * (self.n ** 2)
        super().__init__(nx=nx_total, nu=plant.nu, ny=plant.ny)

    def dynamics(self, t: float, x_ext: np.ndarray, u: np.ndarray, d: Optional[np.ndarray] = None) -> np.ndarray:
        x_plant = x_ext[:self.n]
        idx1 = self.n + self.n**2
        Omega_y = x_ext[self.n : idx1].reshape((self.n, self.n))
        Omega_u = x_ext[idx1 :].reshape((self.n, self.n))
        
        u_arr = np.atleast_1d(u)
        dx_plant = self.plant.dynamics(t, x_plant, u_arr, d)
        y = self.plant.output(t, x_plant, u_arr)[0]
        
        dOmega_y = self.A0 @ Omega_y + np.eye(self.n) * y
        dOmega_u = self.A0 @ Omega_u + np.eye(self.n) * u_arr[0]
        
        return np.concatenate([dx_plant.flatten(), dOmega_y.flatten(), dOmega_u.flatten()])

    def output(self, t: float, x_ext: np.ndarray, u: Optional[np.ndarray] = None) -> np.ndarray:
        return self.plant.output(t, x_ext[:self.n], u)

# ============================================================================
# 3. CONTROLLERS & FILTERS
# ============================================================================
class Controller(ABC):
    def __init__(self, n_ctrl_states: int, nu: int, u_min: float = -np.inf, u_max: float = np.inf):
        self.n_ctrl_states, self.nu, self.u_min, self.u_max = n_ctrl_states, nu, u_min, u_max

    def get_control(self, t: float, y: np.ndarray, ym: Optional[np.ndarray], g: np.ndarray, ctrl_state: np.ndarray, x: Optional[np.ndarray] = None, xm: Optional[np.ndarray] = None) -> np.ndarray:
        u = self.compute_control(t, y, ym, g, ctrl_state, x, xm)
        return np.clip(np.atleast_1d(u), self.u_min, self.u_max)

    @abstractmethod
    def compute_control(self, t, y, ym, g, ctrl_state, x=None, xm=None) -> np.ndarray: pass
    @abstractmethod
    def ctrl_dynamics(self, t, y, ym, g, ctrl_state, u, x=None, xm=None) -> np.ndarray: pass

class ZeroController(Controller):
    """Simple controller that outputs u=0. Useful for open-loop simulation."""
    def __init__(self, nu: int):
        super().__init__(n_ctrl_states=0, nu=nu)

    def compute_control(self, t, y, ym, g, ctrl_state, x=None, xm=None):
        return np.zeros(self.nu)

    def ctrl_dynamics(self, t, y, ym, g, ctrl_state, u):
        return np.array([])

class ModularController(Controller):
    def __init__(self, n_ctrl_states: int, nu: int, control_law: Callable, adaptation_law: Callable, u_min=-np.inf, u_max=np.inf):
        super().__init__(n_ctrl_states, nu, u_min, u_max)
        self.control_law, self.adaptation_law = control_law, adaptation_law

    def compute_control(self, t, y, ym, g, ctrl_state, x=None, xm=None): return self.control_law(t, y, ym, g, ctrl_state, x, xm)
    def ctrl_dynamics(self, t, y, ym, g, ctrl_state, u, x=None, xm=None): return np.atleast_1d(self.adaptation_law(t, y, ym, g, ctrl_state, u, x, xm))

class StateVariableFilters:
    """ Generates SVF signals v1, v2 (Eq 7.4, 7.5) """
    def __init__(self, Lambda: np.ndarray, zeta: np.ndarray):
        self.Lambda, self.zeta = np.atleast_2d(Lambda), np.atleast_1d(zeta)

    def derivatives(self, v1: np.ndarray, v2: np.ndarray, u: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dv1 = self.Lambda @ v1 + self.zeta * u[0]
        dv2 = self.Lambda @ v2 + self.zeta * y[0]
        return dv1, dv2

    def get_omega(self, v1: np.ndarray, v2: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.concatenate([v1, v2, np.atleast_1d(y)])

class AugmentedErrorGenerator:
    """
    Generates the augmented error \\hat{\\epsilon} (Eq 8.5 & 8.11).
    Integrates X_phi_bar (matrix state) and x_theta_phi (vector state).
    Dimensions: 
    - Bm is (order, 1). phi is (dim_phi,). 
    - Bm @ phi.reshape(1, -1) creates an (order, dim_phi) matrix cleanly.
    """
    def __init__(self, Am: np.ndarray, Bm: np.ndarray, Cm: np.ndarray, dim_phi: int):
        self.Am, self.Bm, self.Cm = np.atleast_2d(Am), np.atleast_2d(Bm), np.atleast_2d(Cm)
        self.order, self.dim_phi = self.Am.shape[0], dim_phi
        self.n_states = self.order * self.dim_phi + self.order

    def process(self, ctrl_state_slice: np.ndarray, epsilon: float, theta_hat: np.ndarray, phi: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        X_phi_bar = ctrl_state_slice[0 : self.order * self.dim_phi].reshape((self.order, self.dim_phi))
        x_th_phi = ctrl_state_slice[self.order * self.dim_phi : ]
        
        phi_bar = (self.Cm @ X_phi_bar).flatten()
        filtered_th_phi = (self.Cm @ x_th_phi)[0]
        
        eps_hat = epsilon - np.dot(theta_hat, phi_bar) + filtered_th_phi
        
        dX_phi_bar = self.Am @ X_phi_bar + self.Bm @ phi.reshape(1, -1)
        dx_th_phi = self.Am @ x_th_phi.reshape(-1, 1) + self.Bm * np.dot(theta_hat, phi)
        
        return eps_hat, phi_bar, np.concatenate([dX_phi_bar.flatten(), dx_th_phi.flatten()])

class DisturbanceExosystemObserver:
    """
    Work 10: Observer for Exosystem (Eq 10.5, 10.6).
    Estimates unmeasurable disturbance f(t) = \\theta_f^T \\xi_f.
    """
    def __init__(self, Gf: np.ndarray, N: np.ndarray, A: np.ndarray, b: np.ndarray):
        self.Gf, self.N, self.A, self.b = np.atleast_2d(Gf), np.atleast_2d(N), np.atleast_2d(A), np.atleast_2d(b)
        self.dim = self.Gf.shape[0]
        self.n_states = self.dim

    def process(self, eta: np.ndarray, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        eta_vec = eta.reshape(-1, 1)
        x_vec = np.atleast_2d(x).reshape(-1, 1)
        u_vec = np.atleast_2d(u).reshape(-1, 1)

        # Eq 10.5
        xi_hat = eta_vec + self.N @ x_vec
        # Eq 10.6
        deta = self.Gf @ eta_vec + (self.Gf @ self.N - self.N @ self.A) @ x_vec - self.N @ self.b @ u_vec

        return xi_hat.flatten(), deta.flatten()

# ============================================================================
# 4. ADAPTATION LAWS & MODIFIERS (Works 1, 2, 4, 8)
# ============================================================================
class GradientLaw:
    def __init__(self, gamma: float): self.gamma = gamma
    def __call__(self, theta: np.ndarray, phi: np.ndarray, eps: float) -> np.ndarray:
        return self.gamma * phi * eps

class SigmaModification:
    def __init__(self, gamma: float, sigma: float): self.gamma, self.sigma = gamma, sigma
    def __call__(self, theta: np.ndarray, phi: np.ndarray, eps: float) -> np.ndarray:
        return -self.sigma * theta + self.gamma * phi * eps

class NormalizedLaw:
    def __init__(self, base_law: Callable): self.base_law = base_law
    def __call__(self, theta: np.ndarray, phi: np.ndarray, eps: float) -> np.ndarray:
        return self.base_law(theta, phi, eps) / (1.0 + np.dot(phi, phi))

class ProjectedLaw:
    def __init__(self, base_law: Callable, b_min: float, index: int = -1):
        self.base_law, self.b_min, self.idx = base_law, b_min, index
    def __call__(self, theta: np.ndarray, phi: np.ndarray, eps: float) -> np.ndarray:
        dtheta = self.base_law(theta, phi, eps)
        if theta[self.idx] <= self.b_min and dtheta[self.idx] < 0:
            dtheta[self.idx] = 0.0
        return dtheta

# ============================================================================
# 5. ADVANCED SCHEMES (Kreisselmeier, Lion, HOT)
# ============================================================================
class ContinuousKreisselmeier:
    """ Work 13 (Eq 13.8) """
    def __init__(self, gamma: float, alpha: float, beta: float, dim: int):
        self.gamma, self.alpha, self.beta, self.dim = gamma, alpha, beta, dim
        self.n_states = dim + dim + (dim**2) + dim

    def get_initial_state(self, theta0: list): return np.concatenate([np.atleast_1d(theta0), np.zeros(self.n_states - self.dim)])

    def __call__(self, ctrl_state: np.ndarray, phi: np.ndarray, eps: float):
        th = ctrl_state[0:self.dim]
        xf1 = ctrl_state[self.dim : 2*self.dim]
        Xf2 = ctrl_state[2*self.dim : 2*self.dim + self.dim**2].reshape((self.dim, self.dim))
        xf3 = ctrl_state[2*self.dim + self.dim**2 :]

        u1, u2, u3 = phi * eps, np.outer(phi, phi), np.outer(phi, phi) @ th
        
        dxf1 = -self.beta * xf1 + self.alpha * u1
        dXf2 = -self.beta * Xf2 + self.alpha * u2
        dxf3 = -self.beta * xf3 + self.alpha * u3
        dth  = self.gamma * (xf1 + Xf2 @ th - xf3)

        return np.concatenate([dth, dxf1, dXf2.flatten(), dxf3])

class ContinuousLion:
    """ Work 14 (Eq 14.5) """
    def __init__(self, gamma: float, filter_params: List[Tuple[float, float]], dim_theta: int):
        self.gamma, self.filters, self.p, self.dim = gamma, filter_params, len(filter_params), dim_theta
        self.n_states = self.dim + (self.dim * self.p) + self.p + self.p

    def get_initial_state(self, theta0: list): return np.concatenate([np.atleast_1d(theta0), np.zeros(self.n_states - self.dim)])

    def __call__(self, ctrl_state: np.ndarray, phi: np.ndarray, eps: float):
        th = ctrl_state[0:self.dim]
        idx1, idx2 = self.dim + self.dim * self.p, self.dim + self.dim * self.p + self.p
        X_phi = ctrl_state[self.dim : idx1].reshape((self.dim, self.p))
        X_eps, X_th = ctrl_state[idx1 : idx2], ctrl_state[idx2 :]

        phiT_th = np.dot(phi, th)
        dX_phi, dX_eps, dX_th = np.zeros_like(X_phi), np.zeros_like(X_eps), np.zeros_like(X_th)

        for i, (alpha, beta) in enumerate(self.filters):
            dX_phi[:, i] = -beta * X_phi[:, i] + alpha * phi
            dX_eps[i] = -beta * X_eps[i] + alpha * eps
            dX_th[i]  = -beta * X_th[i]  + alpha * phiT_th

        W = X_phi
        dth = self.gamma * W @ (X_eps + X_th - W.T @ th)

        return np.concatenate([dth, dX_phi.flatten(), dX_eps, dX_th])

class ContinuousHOT:
    """ 
    Work 9: High-Order Tuner (Eq 9.6).
    Speeds up convergence by avoiding denominator normalization.
    """
    def __init__(self, mu: float, A_bar: np.ndarray, b_bar: np.ndarray, c_bar: np.ndarray, dim_theta: int):
        self.mu, self.dim = mu, dim_theta
        self.A_bar, self.b_bar, self.c_bar = np.atleast_2d(A_bar), np.atleast_2d(b_bar), np.atleast_2d(c_bar)
        self.k = self.A_bar.shape[0]
        # states: theta_hat (dim) + eta (k x dim)
        self.n_states = self.dim + (self.k * self.dim)

    def get_initial_state(self, theta0: list): return np.concatenate([np.atleast_1d(theta0), np.zeros(self.n_states - self.dim)])

    def __call__(self, ctrl_state: np.ndarray, omega_bar: np.ndarray, eps: float):
        th_hat = ctrl_state[0:self.dim]
        eta = ctrl_state[self.dim :].reshape((self.k, self.dim))

        # Eq 9.6: dot{\hat{\theta}} = \bar{\omega} * eps
        dth = omega_bar * eps
        
        # Eq 9.6: dot{\eta} = (1 + mu * ||\bar{\omega}||^2) * (\bar{A} \eta + \bar{b} \hat{\theta}^T)
        norm_factor = 1.0 + self.mu * np.dot(omega_bar, omega_bar)
        deta = norm_factor * (self.A_bar @ eta + self.b_bar @ th_hat.reshape(1, -1))

        return np.concatenate([dth, deta.flatten()])

# ============================================================================
# 6. SIMULATOR & VISUALIZER
# ============================================================================
class OpenLoopSimulator:
    def __init__(self, system: System, input_signal: Optional[Signal] = None):
        self.system = system
        self.input_signal = input_signal if input_signal else ConstantSignal(0.0)

    def _dynamics(self, t: float, x: np.ndarray) -> np.ndarray:
        u = self.input_signal(t)
        return self.system.dynamics(t, x, u)

    def simulate(self, t_span: Tuple[float, float], x0: np.ndarray, dt: float = 0.01) -> Dict[str, Any]:
        sol = solve_ivp(self._dynamics, t_span, np.atleast_1d(x0), t_eval=np.arange(t_span[0], t_span[1], dt))
        u_hist = np.array([self.input_signal(t) for t in sol.t]).T
        y_hist = np.array([self.system.output(t, sol.y[:, i], u_hist[:, i]) for i, t in enumerate(sol.t)]).T
        return {'t': sol.t, 'x': sol.y, 'u': u_hist, 'y': y_hist}

class AdaptiveSimulator:
    def __init__(self, plant: System, controller: Controller, ref_model: Optional[System] = None,
                 reference_signal: Optional[Signal] = None, disturbance_signal: Optional[Signal] = None):
        self.plant, self.controller, self.ref_model = plant, controller, ref_model
        self.ref_signal = reference_signal if reference_signal else ConstantSignal(0.0)
        self.dist_signal = disturbance_signal if disturbance_signal else ConstantSignal(0.0)

    def _unpack(self, state_ext: np.ndarray):
        nx, nc = self.plant.nx, self.controller.n_ctrl_states
        nxm = self.ref_model.nx if self.ref_model else 0
        return state_ext[0:nx], state_ext[nx:nx+nxm] if self.ref_model else None, state_ext[nx+nxm:nx+nxm+nc]

    def _closed_loop_dynamics(self, t: float, state_ext: np.ndarray) -> np.ndarray:
        x, xm, ctrl_state = self._unpack(state_ext)
        g, d = self.ref_signal(t), self.dist_signal(t)

        y = self.plant.output(t, x)
        ym = self.ref_model.output(t, xm) if self.ref_model else None

        u = self.controller.get_control(t, y, ym, g, ctrl_state, x=x, xm=xm)
        dx = self.plant.dynamics(t, x, u, d)
        dxm = self.ref_model.dynamics(t, xm, g) if self.ref_model else np.array([])
        dctrl = self.controller.ctrl_dynamics(t, y, ym, g, ctrl_state, u, x=x, xm=xm)

        return np.concatenate([dx, dxm, dctrl])

    def simulate(self, t_span: Tuple[float, float], x0: np.ndarray, ctrl0: np.ndarray, 
                 xm0: Optional[np.ndarray] = None, dt: float = 0.01) -> Dict[str, Any]:
        xm0_arr = np.atleast_1d(xm0) if xm0 is not None else np.array([])
        state0 = np.concatenate([np.atleast_1d(x0), xm0_arr, np.atleast_1d(ctrl0)])
        
        sol = solve_ivp(self._closed_loop_dynamics, t_span, state0, t_eval=np.arange(t_span[0], t_span[1], dt))

        nx, nxm, nc = self.plant.nx, self.ref_model.nx if self.ref_model else 0, self.controller.n_ctrl_states

        hist = {
            't': sol.t, 'x': sol.y[0:nx, :], 'xm': sol.y[nx:nx+nxm, :] if self.ref_model else None,
            'ctrl_state': sol.y[nx+nxm:nx+nxm+nc, :], 'u': np.zeros((self.plant.nu, len(sol.t)))
        }

        # Deterministic feedforward reconstruction of u(t)
        for i, t in enumerate(sol.t):
            x_i, ctrl_i = hist['x'][:, i], hist['ctrl_state'][:, i]
            xm_i = hist['xm'][:, i] if self.ref_model else None
            y_i = self.plant.output(t, x_i)
            ym_i = self.ref_model.output(t, xm_i) if self.ref_model else None
            hist['u'][:, i] = self.controller.get_control(t, y_i, ym_i, self.ref_signal(t), ctrl_i, x=x_i, xm=xm_i)

        return hist

class Visualizer:
    @staticmethod
    def plot(history: Dict[str, Any], title: str = "Adaptive Control", true_theta_func: Callable = None, plot_indices: List[int] = None):
        t = history['t']
        fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        fig.suptitle(title, fontsize=14)

        for i in range(history['x'].shape[0]):
            axs[0].plot(t, history['x'][i], label=f'Plant $x_{i+1}$')
            if history['xm'] is not None and i < history['xm'].shape[0]:
                axs[0].plot(t, history['xm'][i], '--', label=f'Ref $x_{{m{i+1}}}$')
        axs[0].set_ylabel('States'); axs[0].legend(loc='upper right'); axs[0].grid(True)

        for i in range(history['u'].shape[0]):
            axs[1].plot(t, history['u'][i], 'g', label=f'Control $u_{i+1}$')
        axs[1].set_ylabel('Control'); axs[1].legend(); axs[1].grid(True)

        indices = plot_indices if plot_indices else range(history['ctrl_state'].shape[0])
        for i in indices:
            axs[2].plot(t, history['ctrl_state'][i], label=f'$\\hat{{\\theta}}_{i+1}$')
        
        if true_theta_func:
            theta_true = np.array([true_theta_func(ti) for ti in t])
            if theta_true.ndim == 1: axs[2].plot(t, theta_true, 'k--', label='True $\\theta$')
            else:
                for j in range(theta_true.shape[1]): axs[2].plot(t, theta_true[:, j], 'k--', alpha=0.7)
        
        axs[2].set_xlabel('Time (s)'); axs[2].set_ylabel('Parameters'); axs[2].legend(); axs[2].grid(True)
        plt.tight_layout()
        plt.show()