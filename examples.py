import numpy as np
import matplotlib.pyplot as plt
from adaptive_control_toolbox import (
    LinearSystem, ModularController, StateVariableFilters, AugmentedErrorGenerator,
    AdaptiveSimulator, Visualizer, SineSignal, NormalizedLaw, ProjectedLaw, GradientLaw, 
    ContinuousKreisselmeier, ContinuousHOT, DisturbanceExosystemObserver
)

# ============================================================================
# EXAMPLE 1: WORK 8 - Full Output Feedback MRAC (Augmented Error + Projection)
# ============================================================================
def example_work8_augmented_error():
    print("Running Work 8: Output Feedback MRAC with Augmented Error (Eq 8.5 & 8.11)...")
    
    a0, a1, b0 = -2.0, -1.0, 3.0 
    plant = LinearSystem(np.array([[0, 1], [-a0, -a1]]), np.array([[0], [b0]]), np.array([[1, 0]]))

    lam = 2.0
    Am = np.array([[0, 1],[-lam**2, -2*lam]])
    Bm = np.array([[0], [lam**2]])
    ref_model = LinearSystem(Am, Bm, np.array([[1, 0]]))

    svf = StateVariableFilters(Lambda=np.array([[-lam]]), zeta=np.array([1.0]))
    aug_gen = AugmentedErrorGenerator(Am, Bm, Cm=np.array([[1, 0]]), dim_phi=4)

    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:4]
        v1, v2 = ctrl_state[4:5], ctrl_state[5:6]
        
        omega = svf.get_omega(v1, v2, y)
        b_hat = th_hat[3]
        
        return (1.0 / b_hat) * (-np.dot(th_hat[0:3], omega) + g[0])

    law = ProjectedLaw(NormalizedLaw(GradientLaw(gamma=15.0)), b_min=0.5, index=3)

    def adaptation_law(t, y, ym, g, ctrl_state, u):
        th_hat = ctrl_state[0:4]
        v1, v2 = ctrl_state[4:5], ctrl_state[5:6]
        aug_state = ctrl_state[6:]
        
        omega = svf.get_omega(v1, v2, y)
        eps = ym[0] - y[0] # Fixed: Explicit unambiguous scalar tracking error
        
        phi = np.concatenate([-omega, -np.atleast_1d(u)])
        eps_hat, phi_bar, daug_state = aug_gen.process(aug_state, eps, th_hat, phi)
        
        dtheta = law(theta=th_hat, phi=phi_bar, eps=eps_hat)
        dv1, dv2 = svf.derivatives(v1, v2, u, y)
        
        return np.concatenate([dtheta, dv1, dv2, daug_state])

    n_states = 6 + aug_gen.n_states 
    controller = ModularController(n_states, nu=1, control_law=control_law, adaptation_law=adaptation_law)
    
    ctrl0 = np.concatenate([[0, 0, 0, 1.0],[0, 0], np.zeros(aug_gen.n_states)])
    
    sim = AdaptiveSimulator(plant, controller, ref_model, reference_signal=SineSignal(1.0, 1.5))
    hist = sim.simulate((0, 25), x0=[0,0], xm0=[0,0], ctrl0=ctrl0)
    
    Visualizer.plot(hist, title="Work 8: Augmented Error MRAC", plot_indices=[0,1,2,3])

# ============================================================================
# EXAMPLE 2: WORK 9 - High-Order Tuner (HOT)
# ============================================================================
def example_work9_hot():
    print("Running Work 9: High-Order Tuner (HOT, Eq 9.6)...")
    
    theta_true = np.array([2.5, -1.0])
    plant = LinearSystem(np.array([[0, 1],[-theta_true[0], -theta_true[1]]]), np.array([[0], [1]]), np.eye(2))
    
    lam = 3.0
    ref_model = LinearSystem(np.array([[0, 1], [-lam**2, -2*lam]]), np.array([[0],[lam**2]]), np.eye(2))

    # A_bar, b_bar, c_bar for relative degree 2 filtering
    A_bar = np.array([[-2.0]])
    b_bar = np.array([[2.0]])
    c_bar = np.array([[1.0]])

    hot = ContinuousHOT(mu=5.0, A_bar=A_bar, b_bar=b_bar, c_bar=c_bar, dim_theta=2)

    def control_law(t, y, ym, g, ctrl_state):
        th_hat = ctrl_state[0:2]
        return -np.dot(th_hat, y) - (lam**2)*y[0] - (2*lam)*y[1] + g[0]

    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eps = ym[0] - y[0]
        
        # In HOT, omega_bar is typically the filtered regressor (psi_hat)
        # Using y as base regressor for state feedback
        eta = ctrl_state[hot.dim :].reshape((hot.k, hot.dim))
        omega_bar = (eta.T @ hot.c_bar).flatten()
        
        return hot(ctrl_state, omega_bar=omega_bar, eps=eps)

    controller = ModularController(hot.n_states, nu=1, control_law=control_law, adaptation_law=adaptation_law)
    sim = AdaptiveSimulator(plant, controller, ref_model, reference_signal=SineSignal(1.0, 2.0))
    hist = sim.simulate((0, 15), x0=[0.5, 0], xm0=[0,0], ctrl0=hot.get_initial_state([0, 0]))
    
    Visualizer.plot(hist, title="Work 9: High-Order Tuner", true_theta_func=lambda t: theta_true, plot_indices=[0,1])

# ============================================================================
# EXAMPLE 3: WORK 10 - Disturbance Exosystem Observer
# ============================================================================
def example_work10_exo():
    print("Running Work 10: Disturbance Exosystem Observer (Eq 10.5, 10.6)...")
    
    # Plant: dot{x} = -2x + u + d_p * f(t)
    A_p, b_p, d_p = np.array([[-2.0]]), np.array([[1.0]]), np.array([[1.0]])
    plant = LinearSystem(A_p, b_p, np.eye(1))
    
    # Exosystem generating f(t) = 3*sin(2t)
    f_sig = SineSignal(3.0, 2.0)
    
    # Exosystem canonical filter matrices
    Gf = np.array([[0, 1], [-4, 0]]) # omega^2 = 4 -> freq = 2
    lf = np.array([[0], [4]])
    
    # N solves N*d_p = lf => N * 1 = [0, 4]^T => N = [[0], [4]]
    N = np.array([[0.0], [4.0]])
    
    observer = DisturbanceExosystemObserver(Gf, N, A_p, b_p)

    def control_law(t, y, ym, g, ctrl_state):
        # We just test the observer in open-loop for this example
        return np.array([0.0])

    def adaptation_law(t, y, ym, g, ctrl_state, u):
        eta = ctrl_state[0:2]
        xi_hat, deta = observer.process(eta, x=y, u=u)
        return deta

    controller = ModularController(observer.n_states, nu=1, control_law=control_law, adaptation_law=adaptation_law)
    
    sim = AdaptiveSimulator(plant, controller, disturbance_signal=f_sig)
    hist = sim.simulate((0, 10), x0=[0.0], ctrl0=[0.0, 0.0])
    
    # Visualizing the Disturbance vs Extracted Estimate
    t = hist['t']
    f_true = np.array([f_sig(ti) for ti in t]).flatten()
    
    # Reconstruct xi_hat
    eta_history = hist['ctrl_state']
    x_history = hist['x']
    xi_hat_history = eta_history + N @ x_history
    f_hat = xi_hat_history[0, :] # assuming f = theta_f^T xi_f where theta_f = [1, 0]

    plt.figure(figsize=(10, 4))
    plt.plot(t, f_true, 'k--', label="True Disturbance f(t)")
    plt.plot(t, f_hat, 'r', label="Estimated Disturbance $\\hat{f}(t)$")
    plt.title("Work 10: Exosystem Observer")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    example_work8_augmented_error()
    print("-" * 50)
    example_work9_hot()
    print("-" * 50)
    example_work10_exo()