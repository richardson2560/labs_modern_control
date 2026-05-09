import numpy as np
import matplotlib.pyplot as plt
from adaptive_control_toolbox import (
    ConstantSignal, SineSignal,
    LinearSystem, NonlinearSystem,
    ZeroController, ModularController,
    StateVariableFilters, AugmentedErrorGenerator,
    DisturbanceExosystemObserver,
    GradientLaw, SigmaModification, NormalizedLaw, ProjectedLaw,
    ContinuousKreisselmeier, ContinuousLion, ContinuousHOT,
    AdaptiveSimulator, Visualizer
)

# ------------------------------------------------------------------------------
# Helper to run a simulation and plot
# ------------------------------------------------------------------------------
def run_simulation(plant, controller, ref_model, ref_signal, dist_signal,
                   x0, ctrl0, xm0, t_span=(0, 20), title="", true_theta=None, plot_indices=None):
    sim = AdaptiveSimulator(plant, controller, ref_model, ref_signal, dist_signal)
    hist = sim.simulate(t_span, x0, ctrl0, xm0, dt=0.01)
    Visualizer.plot(hist, title=title, true_theta_func=true_theta, plot_indices=plot_indices)
    return hist

# ------------------------------------------------------------------------------
# Test 1: Basic signals and systems
# ------------------------------------------------------------------------------
def test_signals_and_systems():
    print("\n=== Test 1: Signals and Systems ===")
    const = ConstantSignal(2.0)
    sine = SineSignal(1.0, 0.5, bias=0.5)
    t_test = np.linspace(0, 5, 100)
    plt.figure()
    plt.plot(t_test, [const(t)[0] for t in t_test], label='Constant')
    plt.plot(t_test, [sine(t)[0] for t in t_test], label='Sine')
    plt.legend(); plt.grid(); plt.title("Signals"); plt.show()

    A = np.array([[-1, 0], [0, -2]])
    B = np.array([[1], [1]])
    C = np.eye(2)
    lin_sys = LinearSystem(A, B, C)
    print(f"LinearSystem: nx={lin_sys.nx}, nu={lin_sys.nu}, ny={lin_sys.ny}")

    def nl_dyn(t, x, u, d):
        return np.array([-x[0] + u[0]**2, -x[1] + u[0]])
    def nl_out(t, x, u):
        return x
    nl_sys = NonlinearSystem(2, 1, 2, nl_dyn, nl_out)
    print(f"NonlinearSystem: nx={nl_sys.nx}, nu={nl_sys.nu}, ny={nl_sys.ny}")

# ------------------------------------------------------------------------------
# Test 2: Open-loop simulation (ZeroController)
# ------------------------------------------------------------------------------
def test_open_loop():
    print("\n=== Test 2: Open-loop (ZeroController) ===")
    plant = LinearSystem(np.array([[-1]]), np.array([[1]]), np.eye(1))
    controller = ZeroController(nu=1)
    sim = AdaptiveSimulator(plant, controller)
    hist = sim.simulate((0, 10), x0=[1.0], ctrl0=np.array([]))
    Visualizer.plot(hist, title="Open-loop (u=0)")

# ------------------------------------------------------------------------------
# Test 3: ModularController with GradientLaw (Work 1 style)
# ------------------------------------------------------------------------------
def test_gradient_adaptive():
    print("\n=== Test 3: Gradient Adaptation (Work 1) ===")
    theta_true = 2.0
    plant = NonlinearSystem(1, 1, 1,
        lambda t, x, u, d: theta_true * x + u,
        lambda t, x, u: x)
    lam = 2.0
    ref_model = LinearSystem(np.array([[-lam]]), np.array([[lam]]), np.eye(1))
    gamma = 5.0
    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0]
        return -th_hat * y - lam * y + lam * g
    grad_law = GradientLaw(gamma)
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        e = ym - y
        return grad_law(ctrl_state, phi=y, eps=e[0])
    controller = ModularController(1, 1, control_law, adaptation_law)
    ref_signal = SineSignal(2.0, 1.0, bias=1.0)
    run_simulation(plant, controller, ref_model, ref_signal, None,
                   x0=[0.5], ctrl0=[0.0], xm0=[0.0],
                   title="Gradient Adaptation (Work1)", true_theta=lambda t: theta_true)

# ------------------------------------------------------------------------------
# Test 4: Sigma-modification and saturation (Works 2, 15)
# ------------------------------------------------------------------------------
def test_sigma_and_saturation():
    print("\n=== Test 4: Sigma-modification + Saturation ===")
    theta_true = 2.0
    plant = NonlinearSystem(1, 1, 1,
        lambda t, x, u, d: theta_true * x + u,
        lambda t, x, u: x)
    lam = 3.0
    ref_model = LinearSystem(np.array([[-lam]]), np.array([[lam]]), np.eye(1))
    sigma_law = SigmaModification(gamma=10.0, sigma=0.5)
    def control_law(t, y, ym, g, ctrl_state):
        return -ctrl_state[0] * y - lam * y + lam * g
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        e = ym - y
        return sigma_law(ctrl_state, phi=y, eps=e[0])
    controller = ModularController(1, 1, control_law, adaptation_law, u_min=-5, u_max=5)
    ref_signal = SineSignal(2.0, 1.0)
    dist_signal = SineSignal(1.0, 10.0)
    run_simulation(plant, controller, ref_model, ref_signal, dist_signal,
                   x0=[0.0], ctrl0=[0.0], xm0=[0.0],
                   title="Sigma-modification + Saturation", true_theta=lambda t: theta_true)

# ------------------------------------------------------------------------------
# Test 5: StateVariableFilters and AugmentedErrorGenerator (Work 8)
# ------------------------------------------------------------------------------
def test_augmented_error_mrac():
    print("\n=== Test 5: Augmented Error MRAC (Work 8) ===")
    a0, a1, b0 = -2.0, -1.0, 3.0
    plant = LinearSystem(np.array([[0,1],[-a0,-a1]]), np.array([[0],[b0]]), np.array([[1,0]]))
    lam = 2.0
    Am = np.array([[0,1],[-lam**2, -2*lam]])
    Bm = np.array([[0],[lam**2]])
    ref_model = LinearSystem(Am, Bm, np.array([[1,0]]))
    svf = StateVariableFilters(Lambda=np.array([[-lam]]), zeta=np.array([1.0]))
    aug_gen = AugmentedErrorGenerator(Am, Bm, Cm=np.array([[1,0]]), dim_phi=4)
    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:4]
        v1, v2 = ctrl_state[4:5], ctrl_state[5:6]
        omega = svf.get_omega(v1, v2, y)
        b_hat = th_hat[3]
        return (1.0 / b_hat) * (-np.dot(th_hat[0:3], omega) + g[0])
    base = GradientLaw(gamma=15.0)
    norm = NormalizedLaw(base)
    proj = ProjectedLaw(norm, b_min=0.5, index=3)
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        th_hat = ctrl_state[0:4]
        v1, v2 = ctrl_state[4:5], ctrl_state[5:6]
        aug_state = ctrl_state[6:]
        omega = svf.get_omega(v1, v2, y)
        eps = ym[0] - y[0]
        phi = np.concatenate([-omega, -np.atleast_1d(u)])
        eps_hat, phi_bar, daug = aug_gen.process(aug_state, eps, th_hat, phi)
        dtheta = proj(th_hat, phi_bar, eps_hat)
        dv1, dv2 = svf.derivatives(v1, v2, u, y)
        return np.concatenate([dtheta, dv1, dv2, daug])
    n_states = 6 + aug_gen.n_states
    controller = ModularController(n_states, 1, control_law, adaptation_law)
    ctrl0 = np.concatenate([[0,0,0,1.0], [0,0], np.zeros(aug_gen.n_states)])
    ref_signal = SineSignal(1.0, 1.5)
    run_simulation(plant, controller, ref_model, ref_signal, None,
                   x0=[0,0], ctrl0=ctrl0, xm0=[0,0], t_span=(0,25),
                   title="Augmented Error MRAC", plot_indices=[0,1,2,3])

# ------------------------------------------------------------------------------
# Test 6: Disturbance Exosystem Observer (Work 10)
# ------------------------------------------------------------------------------
def test_exosystem_observer():
    print("\n=== Test 6: Disturbance Exosystem Observer (Work 10) ===")
    A_p, b_p, d_p = np.array([[-2.0]]), np.array([[1.0]]), np.array([[1.0]])
    plant = LinearSystem(A_p, b_p, np.eye(1))
    f_sig = SineSignal(3.0, 2.0)
    Gf = np.array([[0,1],[-4,0]])
    lf = np.array([[0],[4]])
    N = np.array([[0.0], [4.0]])  # because d_p = 1
    observer = DisturbanceExosystemObserver(Gf, N, A_p, b_p)
    def control_law(t, y, ym, g, ctrl_state):
        return np.array([0.0])
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eta = ctrl_state[0:2]
        xi_hat, deta = observer.process(eta, x=y, u=u)
        return deta
    controller = ModularController(observer.n_states, 1, control_law, adaptation_law)
    sim = AdaptiveSimulator(plant, controller, disturbance_signal=f_sig)
    hist = sim.simulate((0, 10), x0=[0.0], ctrl0=[0.0, 0.0])
    t = hist['t']
    f_true = np.array([f_sig(ti) for ti in t]).flatten()
    eta = hist['ctrl_state']
    x = hist['x']
    xi_hat = eta + N @ x
    f_hat = xi_hat[0, :]
    plt.figure(figsize=(10,4))
    plt.plot(t, f_true, 'k--', label='True f(t)')
    plt.plot(t, f_hat, 'r', label=r'Estimated $\hat{f}(t)$')   # raw string para evitar escape
    plt.title("Exosystem Observer (Work 10)")
    plt.legend(); plt.grid(); plt.tight_layout(); plt.show()

# ------------------------------------------------------------------------------
# Test 7: ContinuousKreisselmeier (Work 13)
# ------------------------------------------------------------------------------
def test_kreisselmeier():
    print("\n=== Test 7: Kreisselmeier Scheme (Work 13) ===")
    theta_true = np.array([1.5, 2.5])
    plant = LinearSystem(np.array([[0,1],[-theta_true[0], -theta_true[1]]]),
                         np.array([[0],[1]]), np.eye(2))
    lam = 3.0
    ref_model = LinearSystem(np.array([[0,1],[-lam**2, -2*lam]]),
                             np.array([[0],[lam**2]]), np.eye(2))
    kreiss = ContinuousKreisselmeier(gamma=25.0, alpha=5.0, beta=5.0, dim=2)
    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:2]
        return -np.dot(th_hat, y) - (lam**2)*y[0] - (2*lam)*y[1] + g[0]
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eps = ym[0] - y[0]
        return kreiss(ctrl_state, phi=y, eps=eps)
    controller = ModularController(kreiss.n_states, 1, control_law, adaptation_law)
    ctrl0 = kreiss.get_initial_state([0,0])
    ref_signal = SineSignal(1.0, 2.0)
    run_simulation(plant, controller, ref_model, ref_signal, None,
                   x0=[0.5,0], ctrl0=ctrl0, xm0=[0,0], t_span=(0,15),
                   title="Kreisselmeier Scheme", true_theta=lambda t: theta_true,
                   plot_indices=[0,1])

# ------------------------------------------------------------------------------
# Test 8: ContinuousLion (Work 14)
# ------------------------------------------------------------------------------
def test_lion():
    print("\n=== Test 8: Lion Scheme (Work 14) ===")
    theta_true = np.array([3.0, 1.5])
    plant = LinearSystem(np.array([[0,1],[-theta_true[0], -theta_true[1]]]),
                         np.array([[0],[1]]), np.eye(2))
    lam = 2.0
    ref_model = LinearSystem(np.array([[0,1],[-lam**2, -2*lam]]),
                             np.array([[0],[lam**2]]), np.eye(2))
    lion = ContinuousLion(gamma=30.0, filter_params=[(2.0,2.0), (5.0,5.0)], dim_theta=2)
    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:2]
        return -np.dot(th_hat, y) - (lam**2)*y[0] - (2*lam)*y[1] + g[0]
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eps = ym[0] - y[0]
        return lion(ctrl_state, phi=y, eps=eps)
    controller = ModularController(lion.n_states, 1, control_law, adaptation_law)
    ctrl0 = lion.get_initial_state([0,0])
    ref_signal = SineSignal(1.0, 3.0)
    run_simulation(plant, controller, ref_model, ref_signal, None,
                   x0=[0,0], ctrl0=ctrl0, xm0=[0,0], t_span=(0,15),
                   title="Lion Scheme", true_theta=lambda t: theta_true,
                   plot_indices=[0,1])

# ------------------------------------------------------------------------------
# Test 9: ContinuousHOT (Work 9)
# ------------------------------------------------------------------------------
def test_hot():
    print("\n=== Test 9: High-Order Tuner (Work 9) ===")
    theta_true = np.array([2.5, -1.0])
    plant = LinearSystem(np.array([[0,1],[-theta_true[0], -theta_true[1]]]),
                         np.array([[0],[1]]), np.eye(2))
    lam = 3.0
    ref_model = LinearSystem(np.array([[0,1],[-lam**2, -2*lam]]),
                             np.array([[0],[lam**2]]), np.eye(2))
    A_bar = np.array([[-2.0]])
    b_bar = np.array([[2.0]])
    c_bar = np.array([[1.0]])
    hot = ContinuousHOT(mu=5.0, A_bar=A_bar, b_bar=b_bar, c_bar=c_bar, dim_theta=2)
    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:2]
        return -np.dot(th_hat, y) - (lam**2)*y[0] - (2*lam)*y[1] + g[0]
    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eps = ym[0] - y[0]
        eta = ctrl_state[hot.dim :].reshape((hot.k, hot.dim))
        omega_bar = (c_bar @ eta).flatten()
        return hot(ctrl_state, omega_bar=omega_bar, eps=eps)
    controller = ModularController(hot.n_states, 1, control_law, adaptation_law)
    ctrl0 = hot.get_initial_state([0,0])
    ref_signal = SineSignal(1.0, 2.0)
    run_simulation(plant, controller, ref_model, ref_signal, None,
                   x0=[0.5,0], ctrl0=ctrl0, xm0=[0,0], t_span=(0,15),
                   title="High-Order Tuner", true_theta=lambda t: theta_true,
                   plot_indices=[0,1])

# ------------------------------------------------------------------------------
# Main: run all tests
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running comprehensive tests for adaptive_control_toolbox")
    test_signals_and_systems()
    test_open_loop()
    test_gradient_adaptive()
    test_sigma_and_saturation()
    test_augmented_error_mrac()
    test_exosystem_observer()
    test_kreisselmeier()
    test_lion()
    test_hot()
    print("\nAll tests completed.")