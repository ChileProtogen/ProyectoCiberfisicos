from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark_s3 import (
    PlantParams,
    SensorConfig,
    compute_metrics,
    predict_mlp,
    simulate_closed_loop,
    train_mlp_model,
)


def estimate_ekf_with_fdi_filter(
    data: dict[str, np.ndarray],
    params: PlantParams,
    ts: float,
    use_filter: bool = True,
    max_dtdt: float = 1.5,
    innov_sigma_mult: float = 3.5,
    q_t: float = 1e-3,
    q_u: float = 2e-4,
    r_meas: float = 5e-2,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    EKF para estado [T_in, U] con filtro opcional de validación física:
    1) Límite físico de derivada |dT/dt| <= max_dtdt
    2) Validación de residuo de innovación frente a sqrt(S_k)
    """
    n = len(data["t"])
    u_est = np.zeros(n)
    rejected_mask = np.zeros(n, dtype=bool)

    x = np.array([data["t_in_meas"][0], params.u0], dtype=float)
    p_cov = np.diag([1.0, 0.5])
    q_cov = np.diag([q_t, q_u])
    r_cov = np.array([[r_meas]])
    h_vec = np.array([[1.0, 0.0]])

    last_valid_t = float(data["t_in_meas"][0])

    for k in range(n):
        if k > 0:
            t_prev, u_prev = x[0], x[1]
            u_in = data["u_ctrl"][k - 1]
            t_amb = data["t_amb_meas"][k - 1]

            dtdt = (
                params.eta * params.p_max * u_in
                - u_prev * params.area * (t_prev - t_amb)
            ) / params.c_th
            x_pred = np.array([t_prev + ts * dtdt, u_prev], dtype=float)

            df_dt = 1.0 - ts * (u_prev * params.area) / params.c_th
            df_du = -ts * params.area * (t_prev - t_amb) / params.c_th
            f_mat = np.array([[df_dt, df_du], [0.0, 1.0]], dtype=float)

            p_pred = f_mat @ p_cov @ f_mat.T + q_cov

            y_meas = float(data["t_in_meas"][k])
            y_res = y_meas - float((h_vec @ x_pred)[0])
            s_innov = float((h_vec @ p_pred @ h_vec.T + r_cov)[0, 0])
            s_std = np.sqrt(max(s_innov, 1e-12))

            slew_rate = abs(y_meas - last_valid_t) / max(ts, 1e-9)
            is_invalid = (slew_rate > max_dtdt) or (abs(y_res) > innov_sigma_mult * s_std)

            if use_filter and is_invalid:
                rejected_mask[k] = True
                x = x_pred
                x[1] = float(np.clip(x[1], 1.0, 30.0))
                p_cov = p_pred
            else:
                k_gain = (p_pred @ h_vec.T) / s_innov
                x = x_pred + (k_gain.flatten() * y_res)
                x[1] = float(np.clip(x[1], 1.0, 30.0))
                p_cov = (np.eye(2) - k_gain @ h_vec) @ p_pred
                last_valid_t = y_meas

        u_est[k] = x[1]

    return u_est, rejected_mask, int(np.sum(rejected_mask))


def run_fdi_validation(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    params = PlantParams()
    cfg = SensorConfig(ts=0.5, snr_db=30.0, adc_bits=10)
    duration = 600.0

    mlp_model, win_len = train_mlp_model(params, cfg, duration=duration, win_len=10)
    sim = simulate_closed_loop(duration, params, cfg, seed=42)

    # Inyección de datos falsos (FDI): salto de +15 °C entre 260 s y 300 s
    sim_fdi = {k: v.copy() for k, v in sim.items()}
    attack_mask = (sim_fdi["t"] >= 260.0) & (sim_fdi["t"] <= 300.0)
    sim_fdi["t_in_meas"][attack_mask] += 15.0

    ekf_unfiltered, _, _ = estimate_ekf_with_fdi_filter(
        sim_fdi, params, cfg.ts, use_filter=False
    )
    ekf_filtered, rejected, n_rej = estimate_ekf_with_fdi_filter(
        sim_fdi, params, cfg.ts, use_filter=True, max_dtdt=1.5, innov_sigma_mult=3.5
    )
    mlp_fdi, _ = predict_mlp(mlp_model, sim_fdi, win_len=win_len)

    m_unfilt = compute_metrics(sim["u_true"], ekf_unfiltered)
    m_filt = compute_metrics(sim["u_true"], ekf_filtered)
    m_mlp = compute_metrics(sim["u_true"], mlp_fdi)

    print(f"Muestras anómalas inyectadas: {int(np.sum(attack_mask))}")
    print(f"Muestras descartadas por filtro físico: {n_rej}")
    print(f"EKF sin filtro  -> RMSE: {m_unfilt['rmse']:.4f}, MAPE: {m_unfilt['mape']:.2f}%")
    print(f"EKF con filtro  -> RMSE: {m_filt['rmse']:.4f}, MAPE: {m_filt['mape']:.2f}%")
    print(f"MLP bajo FDI    -> RMSE: {m_mlp['rmse']:.4f}, MAPE: {m_mlp['mape']:.2f}%")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)

    axes[0].plot(sim_fdi["t"], sim["t_in_true"], label="T_in real", linewidth=1.5)
    axes[0].plot(sim_fdi["t"], sim_fdi["t_in_meas"], label="T_in medida con ataque FDI (+15 °C)", alpha=0.8, linewidth=1.1)
    axes[0].axvspan(260.0, 300.0, color="red", alpha=0.12, label="Ventana ataque FDI (260–300 s)")
    axes[0].set_ylabel("Temperatura [°C]")
    axes[0].set_title("Validación ante Ataque FDI y Filtro Físico (Ts = 0.5 s, SNR = 30 dB)")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(sim["t"], sim["u_true"], label="U(t) real", linewidth=1.8)
    axes[1].plot(sim["t"], ekf_unfiltered, label="U_hat EKF sin filtro", linewidth=1.2, alpha=0.85)
    axes[1].plot(sim["t"], ekf_filtered, label="U_hat EKF con filtro físico", linewidth=1.4)
    axes[1].plot(sim["t"], mlp_fdi, label="U_hat MLP bajo FDI", linewidth=1.1, alpha=0.8)
    axes[1].axvline(params.t0_degrad, linestyle=":", color="black", label="Inicio degradación (200 s)")
    axes[1].set_xlabel("Tiempo [s]")
    axes[1].set_ylabel("U(t) [W/(m²·K)]")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_img = output_dir / "validacion_fdi.png"
    plt.savefig(out_img, dpi=180)
    plt.close(fig)
    print(f"Gráfico guardado en: {out_img}")


if __name__ == "__main__":
    run_fdi_validation(Path("resultados_s3"))