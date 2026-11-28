from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class PlantParams:
    c_th: float = 1200.0        # Capacidad térmica [J/K]
    p_max: float = 500.0        # Potencia máxima del calefactor [W]
    area: float = 1.5           # Área efectiva de transferencia [m^2]
    eta: float = 1.0            # Eficiencia del calefactor [-]
    u0: float = 8.0             # Coeficiente inicial U(t) [W/(m^2*K)]
    alpha: float = 3e-4         # Tasa de degradación [1/s]
    t0_degrad: float = 200.0    # Instante de inicio de degradación [s]
    t_amb: float = 20.0         # Temperatura ambiente [°C]
    kp: float = 0.08            # Ganancia proporcional PI [1/°C]
    ki: float = 0.004           # Ganancia integral PI [1/(°C*s)]


@dataclass
class SensorConfig:
    ts: float = 0.5             # Período de muestreo [s]
    snr_db: float = 30.0        # Relación señal a ruido [dB]
    adc_bits: int = 10          # Resolución del cuantizador ADC [bits]
    t_min: float = 0.0          # Límite inferior rango ADC [°C]
    t_max: float = 100.0        # Límite superior rango ADC [°C]


def u_true_profile(t: float, params: PlantParams) -> float:
    """Coeficiente global de transferencia térmica U(t) con degradación lineal."""
    elapsed = max(0.0, t - params.t0_degrad)
    return params.u0 * (1.0 + params.alpha * elapsed)


def setpoint_profile(t: float) -> float:
    """Perfil de referencia dinámico (escalones + rampa) para excitación persistente."""
    if t < 150.0:
        return 35.0
    if t < 300.0:
        return 45.0
    if t < 450.0:
        # Rampa descendente de 45 °C a 38 °C
        return 45.0 - (7.0 * (t - 300.0) / 150.0)
    return 42.0


def quantize_adc(signal: np.ndarray, bits: int, v_min: float, v_max: float) -> np.ndarray:
    """Cuantizador uniforme de b bits sobre [v_min, v_max]."""
    levels = (2 ** bits) - 1
    clipped = np.clip(signal, v_min, v_max)
    step = (v_max - v_min) / levels
    return np.round((clipped - v_min) / step) * step + v_min


def add_awgn_by_snr(signal: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Añade ruido gaussiano blanco según SNR en dB."""
    sig_power = np.mean((signal - np.mean(signal)) ** 2)
    if sig_power < 1e-12:
        sig_power = 1e-4
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def simulate_closed_loop(
    duration: float,
    params: PlantParams,
    sensor_cfg: SensorConfig,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Simula la planta térmica en lazo cerrado con controlador PI y perturbaciones ADC/SNR."""
    rng = np.random.default_rng(seed)
    ts = sensor_cfg.ts
    n_steps = int(np.floor(duration / ts)) + 1

    t_arr = np.zeros(n_steps)
    t_in_true = np.zeros(n_steps)
    t_in_meas = np.zeros(n_steps)
    t_amb_meas = np.zeros(n_steps)
    t_sp = np.zeros(n_steps)
    u_ctrl = np.zeros(n_steps)
    u_true = np.zeros(n_steps)

    t_in_true[0] = params.t_amb
    u_true[0] = u_true_profile(0.0, params)

    # Desviación estándar aproximada del ruido según rango típico de operación (~20 °C)
    noise_std_tin = np.sqrt((20.0 ** 2 / 8.0) / (10.0 ** (sensor_cfg.snr_db / 10.0)))
    noise_std_tamb = np.sqrt(1e-4 / (10.0 ** (sensor_cfg.snr_db / 10.0)))

    integral_err = 0.0
    sub_dt = min(0.05, ts / 5.0)
    n_sub = max(1, int(np.round(ts / sub_dt)))
    dt_step = ts / n_sub

    for k in range(n_steps):
        tk = k * ts
        t_arr[k] = tk
        t_sp[k] = setpoint_profile(tk)
        u_true[k] = u_true_profile(tk, params)

        # Medición en tiempo real con ruido gaussiano + cuantización ADC
        tin_noisy = t_in_true[k] + rng.normal(0.0, noise_std_tin)
        t_in_meas[k] = float(
            quantize_adc(np.array([tin_noisy]), sensor_cfg.adc_bits, sensor_cfg.t_min, sensor_cfg.t_max)[0]
        )

        tamb_noisy = params.t_amb + rng.normal(0.0, noise_std_tamb)
        t_amb_meas[k] = float(
            quantize_adc(np.array([tamb_noisy]), sensor_cfg.adc_bits, sensor_cfg.t_min, sensor_cfg.t_max)[0]
        )

        # Controlador PI discreto con anti-windup (clamping)
        err = t_sp[k] - t_in_meas[k]
        candidate_int = integral_err + err * ts
        u_unsat = params.kp * err + params.ki * candidate_int
        u_sat = float(np.clip(u_unsat, 0.0, 1.0))

        # Solo integra si no está saturado o si el error ayuda a salir de saturación
        if (0.0 < u_unsat < 1.0) or (u_unsat >= 1.0 and err < 0.0) or (u_unsat <= 0.0 and err > 0.0):
            integral_err = candidate_int

        u_ctrl[k] = u_sat

        # Integración de la planta continua hasta k + 1
        if k < n_steps - 1:
            t_sim = t_in_true[k]
            for s in range(n_sub):
                t_now = tk + s * dt_step
                u_inst = u_true_profile(t_now, params)
                dtdt = (
                    params.eta * params.p_max * u_ctrl[k]
                    - u_inst * params.area * (t_sim - params.t_amb)
                ) / params.c_th
                t_sim += dtdt * dt_step
            t_in_true[k + 1] = t_sim

    return {
        "t": t_arr,
        "t_sp": t_sp,
        "t_in_true": t_in_true,
        "t_in_meas": t_in_meas,
        "t_amb_meas": t_amb_meas,
        "u_ctrl": u_ctrl,
        "u_true": u_true,
    }


def build_window_features(data: dict[str, np.ndarray], win_len: int = 10) -> np.ndarray:
    """
    Construye matriz de características de ventana deslizante (n_samples, win_len * 4)
    con [T_in_meas, T_amb_meas, u_ctrl, delta_T_in].
    """
    tin = data["t_in_meas"]
    tamb = data["t_amb_meas"]
    uctrl = data["u_ctrl"]
    dtin = np.concatenate([[0.0], np.diff(tin)])

    feat_per_step = np.column_stack([tin, tamb, uctrl, dtin])
    n_samples = len(tin)
    windows = np.zeros((n_samples, win_len * 4), dtype=float)

    for k in range(n_samples):
        start = max(0, k - win_len + 1)
        chunk = feat_per_step[start : k + 1]
        if len(chunk) < win_len:
            pad = np.repeat(chunk[:1], win_len - len(chunk), axis=0)
            chunk = np.vstack([pad, chunk])
        windows[k] = chunk.flatten()

    return windows


def train_mlp_model(
    params: PlantParams,
    train_cfg: SensorConfig,
    duration: float = 600.0,
    win_len: int = 10,
    seeds: tuple[int, ...] = (101, 202, 303),
) -> tuple[Pipeline, int]:
    """Entrena un MLPRegressor escalado en condiciones nominales."""
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    for sd in seeds:
        sim = simulate_closed_loop(duration, params, train_cfg, seed=sd)
        x_list.append(build_window_features(sim, win_len=win_len))
        y_list.append(sim["u_true"])

    x_train = np.vstack(x_list)
    y_train = np.concatenate(y_list)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-2,
            learning_rate_init=2e-3,
            max_iter=800,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=42,
        )),
    ])
    model.fit(x_train, y_train)
    return model, win_len


def predict_mlp(
    model: Pipeline,
    data: dict[str, np.ndarray],
    win_len: int,
) -> tuple[np.ndarray, float]:
    """Genera estimación de U(t) con el MLP y mide latencia promedio por muestra en ms."""
    x_eval = build_window_features(data, win_len=win_len)
    n_samples = len(x_eval)

    t_start = time.perf_counter()
    u_pred = model.predict(x_eval)
    elapsed_ms = ((time.perf_counter() - t_start) / max(1, n_samples)) * 1000.0

    u_pred = np.clip(u_pred, 1.0, 30.0)
    return u_pred, elapsed_ms


def estimate_ekf(
    data: dict[str, np.ndarray],
    params: PlantParams,
    ts: float,
    q_t: float = 1e-3,
    q_u: float = 2e-4,
    r_meas: float = 5e-2,
) -> tuple[np.ndarray, float]:
    """
    Filtro de Kalman Extendido (EKF) para estado [T_in, U].
    Retorna estimación de U(t) y latencia promedio por muestra en ms.
    """
    n = len(data["t"])
    u_est = np.zeros(n)

    x = np.array([data["t_in_meas"][0], params.u0], dtype=float)
    p_cov = np.diag([1.0, 0.5])
    q_cov = np.diag([q_t, q_u])
    r_cov = np.array([[r_meas]])
    h_vec = np.array([[1.0, 0.0]])

    t_start = time.perf_counter()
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

            y_res = data["t_in_meas"][k] - h_vec @ x_pred
            s_innov = (h_vec @ p_pred @ h_vec.T + r_cov)[0, 0]
            k_gain = (p_pred @ h_vec.T) / s_innov

            x = x_pred + (k_gain.flatten() * y_res[0])
            x[1] = float(np.clip(x[1], 1.0, 30.0))
            p_cov = (np.eye(2) - k_gain @ h_vec) @ p_pred

        u_est[k] = x[1]

    elapsed_ms = ((time.perf_counter() - t_start) / max(1, n)) * 1000.0
    return u_est, elapsed_ms


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula RMSE y MAPE."""
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err / np.maximum(np.abs(y_true), 1e-8))) * 100.0)
    return {"rmse": rmse, "mape": mape}


def run_benchmark(output_dir: Path) -> list[dict[str, float | str | int]]:
    """Entrena el MLP en condición nominal y evalúa EKF vs. MLP en Ts, SNR y bits ADC."""
    output_dir.mkdir(parents=True, exist_ok=True)
    params = PlantParams()
    duration = 600.0

    train_cfg = SensorConfig(ts=0.5, snr_db=30.0, adc_bits=10)
    mlp_model, win_len = train_mlp_model(params, train_cfg, duration=duration, win_len=10)

    ts_values = [0.1, 0.5, 1.0]
    adc_values = [8, 10, 12]
    snr_values = [20.0, 30.0, 40.0]
    rows: list[dict[str, float | str | int]] = []

    for ts in ts_values:
        for bits in adc_values:
            rmse_ekf_by_snr: dict[float, float] = {}
            rmse_mlp_by_snr: dict[float, float] = {}
            batch_rows: list[dict[str, float | str | int]] = []

            for snr in snr_values:
                cfg = SensorConfig(ts=ts, snr_db=snr, adc_bits=bits)
                sim = simulate_closed_loop(duration, params, cfg, seed=42)

                ekf_pred, ekf_ms = estimate_ekf(sim, params, ts)
                mlp_pred, mlp_ms = predict_mlp(mlp_model, sim, win_len=win_len)

                m_ekf = compute_metrics(sim["u_true"], ekf_pred)
                m_mlp = compute_metrics(sim["u_true"], mlp_pred)
                ctrl_rmse = float(np.sqrt(np.mean((sim["t_sp"] - sim["t_in_true"]) ** 2)))

                rmse_ekf_by_snr[snr] = m_ekf["rmse"]
                rmse_mlp_by_snr[snr] = m_mlp["rmse"]

                batch_rows.append({
                    "ts_s": ts,
                    "snr_db": snr,
                    "adc_bits": bits,
                    "ctrl_rmse_c": round(ctrl_rmse, 4),
                    "ekf_rmse": round(m_ekf["rmse"], 4),
                    "ekf_mape_pct": round(m_ekf["mape"], 2),
                    "ekf_latency_ms": round(ekf_ms, 4),
                    "mlp_rmse": round(m_mlp["rmse"], 4),
                    "mlp_mape_pct": round(m_mlp["mape"], 2),
                    "mlp_latency_ms": round(mlp_ms, 4),
                })

            s_snr_ekf = (rmse_ekf_by_snr[20.0] - rmse_ekf_by_snr[40.0]) / max(rmse_ekf_by_snr[40.0], 1e-8)
            s_snr_mlp = (rmse_mlp_by_snr[20.0] - rmse_mlp_by_snr[40.0]) / max(rmse_mlp_by_snr[40.0], 1e-8)

            for r in batch_rows:
                r["s_snr_ekf"] = round(s_snr_ekf, 4)
                r["s_snr_mlp"] = round(s_snr_mlp, 4)
                rows.append(r)

    csv_path = output_dir / "kpis_benchmark_s3.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ref_cfg = SensorConfig(ts=0.5, snr_db=30.0, adc_bits=10)
    ref_sim = simulate_closed_loop(duration, params, ref_cfg, seed=42)
    ref_ekf, _ = estimate_ekf(ref_sim, params, ref_cfg.ts)
    ref_mlp, _ = predict_mlp(mlp_model, ref_sim, win_len=win_len)

    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)

    axes[0].plot(ref_sim["t"], ref_sim["t_in_true"], label="T_in real", linewidth=1.6)
    axes[0].plot(ref_sim["t"], ref_sim["t_in_meas"], label="T_in medida (ruido + 10-bit ADC)", alpha=0.75, linewidth=1.0)
    axes[0].plot(ref_sim["t"], ref_sim["t_sp"], linestyle="--", color="gray", label="Setpoint dinámico (PI)")
    axes[0].set_ylabel("Temperatura [°C]")
    axes[0].set_title("Dinámica Térmica con Control PI y Estimación de U(t) (Ts = 0.5 s, SNR = 30 dB)")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ref_sim["t"], ref_sim["u_true"], label="U(t) real", linewidth=1.8)
    axes[1].plot(ref_sim["t"], ref_ekf, label="U_hat EKF (Físico-Informado)", linewidth=1.3)
    axes[1].plot(ref_sim["t"], ref_mlp, label="U_hat MLP (Basado en Datos)", alpha=0.85, linewidth=1.2)
    axes[1].axvline(params.t0_degrad, linestyle=":", color="red", label="Inicio degradación (200 s)")
    axes[1].set_xlabel("Tiempo [s]")
    axes[1].set_ylabel("U(t) [W/(m²·K)]")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / "comparacion_s3_ts05.png"
    plt.savefig(plot_path, dpi=180)
    plt.close(fig)

    print(f"CSV guardado en: {csv_path}")
    print(f"Gráfico guardado en: {plot_path}")
    return rows


if __name__ == "__main__":
    results = run_benchmark(Path("resultados_s3"))
    for row in results:
        print(row)