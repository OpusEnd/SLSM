import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import iqr

warnings.filterwarnings("ignore")

# =========================
# 统一参数配置区（只改这里）
# =========================
BASE_PATH = r"E:\WGA\LWGA"
CELL_START = 1
CELL_END =44

# 物理参数
PHYSICAL_PARAMS = {
    "lambda": 638.0,      # 入射波长 (nm)
    "n_glass": 2.35,      # 玻璃折射率
    "n_solution": 1.39,   # 溶液折射率
    "theta": 65.0,        # 入射角 (度)
    "kB": 1.38e-23,       # 玻尔兹曼常数 (J/K)
    "T": 298.0            # 温度 (K)
}

# GK/拟合参数
MIN_TRACK_POINTS = 10
MIN_CLEAN_POINTS = 5
ZSCORE_THRESHOLD = 5
MIN_PROBABILITY = 1e-6
MIN_R2 = 0.5

# 分箱参数
MIN_BINS = 8
MAX_BINS = 50
PENALTY_LOW_K = 8
PENALTY_HIGH_K = 40
PENALTY_SCALE = 0.8


def analyze_all_cells_with_gk():
    print("=== 开始批量处理细胞 (不做荧光标注，输出单一结果表) ===")
    print(
        "物理参数: lambda={:.0f}nm, n_glass={:.2f}, n_solution={:.2f}, theta={:.0f}°, T={:.0f}K".format(
            PHYSICAL_PARAMS["lambda"],
            PHYSICAL_PARAMS["n_glass"],
            PHYSICAL_PARAMS["n_solution"],
            PHYSICAL_PARAMS["theta"],
            PHYSICAL_PARAMS["T"]
        )
    )

    for cell_num in range(CELL_START, CELL_END + 1):
        cell_str = f"cell_{cell_num:03d}"

        scatter_path = os.path.join(BASE_PATH, cell_str, "sanshe")
        csv_path = os.path.join(BASE_PATH, cell_str, "allspots3.csv")
        output_path = os.path.join(BASE_PATH, cell_str, "frature.csv")
        plots_folder = os.path.join(BASE_PATH, cell_str, "GK_plots")

        print(f"\n--- 处理细胞 {cell_str} ({cell_num}) ---")

        if not os.path.isdir(scatter_path):
            print(f"跳过: 散射文件夹不存在 - {scatter_path}")
            continue

        if not os.path.isfile(csv_path):
            print(f"跳过: CSV文件不存在 - {csv_path}")
            continue

        os.makedirs(plots_folder, exist_ok=True)

        try:
            analyze_single_cell_with_gk(
                csv_path=csv_path,
                output_path=output_path,
                plots_folder=plots_folder
            )
            print(f"✓ 完成处理 {cell_str}")
        except Exception as e:
            print(f"✗ 处理 {cell_str} 时出错: {e}")

    print("\n=== 批量处理完成 ===")

    successful_count = 0
    for cell_num in range(CELL_START, CELL_END + 1):
        cell_str = f"cell_{cell_num:03d}"
        out_file = os.path.join(BASE_PATH, cell_str, "allspots.csv")
        if os.path.isfile(out_file):
            try:
                data = pd.read_csv(out_file)
                if len(data) > 0:
                    successful_count += 1
            except Exception:
                pass

    total = CELL_END - CELL_START + 1
    print(f"成功处理的细胞数量: {successful_count}/{total}")


def analyze_single_cell_with_gk(csv_path, output_path, plots_folder):
    track_data = read_track_data(csv_path)
    if track_data is None or track_data.empty:
        raise ValueError("无法读取追踪数据文件")

    if "TOTAL_INTENSITY" not in track_data.columns:
        raise ValueError("CSV文件中缺少TOTAL_INTENSITY列")

    all_results = process_tracks_with_gk(
        track_data=track_data,
        plots_folder=plots_folder
    )

    save_results(all_results, output_path, "allspots")

    print(f"总亮点数量: {len(all_results)}")


def read_track_data(csv_path):
    try:
        track_data = pd.read_csv(csv_path)
        required_columns = [
            "TRACK_ID", "POSITION_X", "POSITION_Y", "POSITION_T",
            "MEAN_INTENSITY", "MIN_INTENSITY", "MAX_INTENSITY",
            "STANDARD_DEVIATION", "TOTAL_INTENSITY"
        ]
        missing = [c for c in required_columns if c not in track_data.columns]
        if missing:
            raise ValueError("CSV文件中缺少必要的列: " + ", ".join(missing))

        print(f"成功读取 {len(track_data)} 行追踪数据")
        return track_data
    except Exception as e:
        print(f"读取CSV文件时出错: {e}")
        return None


def process_tracks_with_gk(track_data, plots_folder):
    track_ids = np.sort(track_data["TRACK_ID"].dropna().unique())
    num_tracks = len(track_ids)

    all_rows = []

    print(f"正在处理 {num_tracks} 个轨迹...")

    stats_failed_fit = 0
    stats_too_short = 0

    for i, track_id in enumerate(track_ids, start=1):
        track_points = track_data[track_data["TRACK_ID"] == track_id].copy()

        features = extract_features(track_points)

        g_param, k_param, status_flag = calculate_gk_parameters(
            total_intensity=track_points["TOTAL_INTENSITY"].to_numpy(dtype=float),
            track_id=int(track_id),
            plots_folder=plots_folder
        )

        if status_flag == "failedFit":
            stats_failed_fit += 1
        elif status_flag == "tooShort":
            stats_too_short += 1

        row = {
            "Track_ID": int(track_id),
            "Total_Length": features["total_length"],
            "Net_Displacement": features["net_displacement"],
            "RMSD": features["rmsd"],
            "Mean_Intensity": features["intensity_mean"],
            "Min_Intensity": features["intensity_min"],
            "Max_Intensity": features["intensity_max"],
            "Standard_Deviation": features["intensity_std"],
            "G_Parameter": g_param,
            "K_Parameter": k_param
        }
        all_rows.append(row)

        if i % 100 == 0 or i == num_tracks:
            print(f"处理轨迹 {i}/{num_tracks}")

    print(f"轨迹统计: 总数 {num_tracks}, 拟合失败 {stats_failed_fit}, 数据不足 {stats_too_short}")

    return pd.DataFrame(all_rows)


def extract_features(track_points):
    sorted_points = track_points.sort_values("POSITION_T")

    x_pos = sorted_points["POSITION_X"].to_numpy(dtype=float)
    y_pos = sorted_points["POSITION_Y"].to_numpy(dtype=float)
    num_points = len(sorted_points)

    if num_points > 1:
        displacements = np.sqrt(np.diff(x_pos) ** 2 + np.diff(y_pos) ** 2)
        total_length = np.sum(displacements)
    else:
        total_length = 0.0

    net_displacement = np.sqrt((x_pos[-1] - x_pos[0]) ** 2 + (y_pos[-1] - y_pos[0]) ** 2)

    if num_points > 1:
        disp_from_start = np.sqrt((x_pos - x_pos[0]) ** 2 + (y_pos - y_pos[0]) ** 2)
        rmsd = np.sqrt(np.mean(disp_from_start ** 2))
    else:
        rmsd = 0.0

    intensity_mean = np.mean(sorted_points["MEAN_INTENSITY"].to_numpy(dtype=float))
    intensity_min = np.min(sorted_points["MIN_INTENSITY"].to_numpy(dtype=float))
    intensity_max = np.max(sorted_points["MAX_INTENSITY"].to_numpy(dtype=float))
    intensity_std = np.mean(sorted_points["STANDARD_DEVIATION"].to_numpy(dtype=float))

    return {
        "total_length": total_length,
        "net_displacement": net_displacement,
        "rmsd": rmsd,
        "intensity_mean": intensity_mean,
        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "intensity_std": intensity_std
    }


def calculate_gk_parameters(total_intensity, track_id, plots_folder):
    if len(total_intensity) < MIN_TRACK_POINTS:
        return np.nan, np.nan, "tooShort"

    try:
        i_e_clean, preprocess_info = preprocess_intensity_data(total_intensity)

        if len(i_e_clean) < MIN_CLEAN_POINTS:
            return np.nan, np.nan, "tooShort"

        l = calculate_decay_length(
            PHYSICAL_PARAMS["lambda"],
            PHYSICAL_PARAMS["n_glass"],
            PHYSICAL_PARAMS["n_solution"],
            PHYSICAL_PARAMS["theta"]
        )

        delta_z = calculate_delta_z(i_e_clean, l)
        g_z, z_bins, counts, bin_info = calculate_free_energy_auto_binned(
            delta_z, PHYSICAL_PARAMS["kB"], PHYSICAL_PARAMS["T"]
        )

        k_f_pn_per_nm, g0, fit_success, fit_stats = fit_elastic_constant_optimized(z_bins, g_z, counts)

        if fit_success:
            g_param = g0
            k_param = k_f_pn_per_nm * 1e-12  # 保持与原逻辑一致
            plot_gk_results(
                z_bins, counts, g_z, k_param, g0, bin_info, fit_stats, preprocess_info, track_id, plots_folder
            )
            return g_param, k_param, "ok"
        return np.nan, np.nan, "failedFit"

    except Exception:
        return np.nan, np.nan, "failedFit"


def preprocess_intensity_data(i_e):
    original_count = len(i_e)

    i_e_physical = i_e[i_e > 0]

    if len(i_e_physical) > 10:
        log_i = np.log(i_e_physical)
        median_log = np.median(log_i)
        mad_log = np.median(np.abs(log_i - median_log))

        z_scores = np.abs((log_i - median_log) / (mad_log + np.finfo(float).eps))
        i_clean = i_e_physical[z_scores < ZSCORE_THRESHOLD]
    else:
        i_clean = i_e_physical

    clean_count = len(i_clean)
    removed_percent = (original_count - clean_count) / original_count * 100 if original_count > 0 else 0.0

    return i_clean, {
        "original_count": original_count,
        "clean_count": clean_count,
        "removed_percent": removed_percent
    }


def calculate_delta_z(i_e, l):
    e_s = np.sqrt(i_e)
    ratios = e_s[:-1] / e_s[1:]
    ratios[ratios <= 0] = 1e-10
    return 2 * l * np.log(ratios)


def calculate_free_energy_auto_binned(delta_z, kB, T):
    optimal_bins, _, quality_score = auto_optimize_bins(delta_z)

    counts, edges = np.histogram(delta_z, bins=optimal_bins)
    z_bins = (edges[:-1] + edges[1:]) / 2.0

    p_z = counts / np.sum(counts)
    valid_idx = p_z >= MIN_PROBABILITY

    z_bins = z_bins[valid_idx]
    p_z = p_z[valid_idx]
    counts = counts[valid_idx]

    if len(p_z) < 3:
        raise ValueError("有效数据点不足")

    kT = kB * T
    g_z = -kT * np.log(p_z)
    g_z = g_z - np.min(g_z)
    g_z = g_z / kT

    return g_z, z_bins, counts, {
        "num_bins": optimal_bins,
        "quality_score": quality_score
    }


def auto_optimize_bins(data):
    n = len(data)

    strategies = ["fd", "scott", "sturges", "sqrt", "rice"]
    candidate_bins = [calculate_bins_by_strategy(data, s) for s in strategies]

    min_bins = max(MIN_BINS, round(np.sqrt(n) / 2))
    max_bins = min(MAX_BINS, round(np.sqrt(n) * 3))
    manual_candidates = np.round(np.linspace(min_bins, max_bins, 5)).astype(int)

    candidate_bins = list(set(candidate_bins + manual_candidates.tolist()))
    candidate_bins = [b for b in candidate_bins if MIN_BINS <= b <= MAX_BINS]

    best_score = -np.inf
    best_bins = round(np.sqrt(n))
    best_edges = None

    for num_bins in candidate_bins:
        try:
            counts, edges = np.histogram(data, bins=num_bins)
            centers = (edges[:-1] + edges[1:]) / 2.0
            score = evaluate_histogram_quality(counts, centers)
            if score > best_score:
                best_score = score
                best_bins = num_bins
                best_edges = edges
        except Exception:
            continue

    return best_bins, best_edges, best_score


def evaluate_histogram_quality(counts, _bin_centers):
    n = np.sum(counts)
    k = len(counts)

    empty_ratio = np.sum(counts == 0) / k if k > 0 else 1.0

    if len(counts) > 2:
        smoothness = np.std(np.diff(counts)) / (np.mean(counts) + np.finfo(float).eps)
    else:
        smoothness = 1.0

    probs = counts / n if n > 0 else np.zeros_like(counts, dtype=float)
    probs = probs[probs > 0]

    entropy_val = -np.sum(probs * np.log(probs)) if len(probs) > 0 else 0.0
    max_entropy = np.log(k) if k > 0 else 1.0
    entropy_score = entropy_val / (max_entropy + np.finfo(float).eps)

    score = 0.4 * (1 - empty_ratio) + 0.3 * (1 - min(smoothness, 1)) + 0.3 * entropy_score

    if k < PENALTY_LOW_K or k > PENALTY_HIGH_K:
        score *= PENALTY_SCALE

    return score


def calculate_bins_by_strategy(data, strategy):
    n = len(data)
    data_range = np.ptp(data)

    s = strategy.lower()
    if s == "fd":
        iqr_val = iqr(data)
        if iqr_val == 0:
            iqr_val = np.std(data)
        bw = 2 * iqr_val / (n ** (1 / 3))
        num_bins = int(np.ceil(data_range / bw)) if bw > 0 else int(np.ceil(np.sqrt(n)))
    elif s == "scott":
        bw = 3.5 * np.std(data) / (n ** (1 / 3))
        num_bins = int(np.ceil(data_range / bw)) if bw > 0 else int(np.ceil(np.sqrt(n)))
    elif s == "sturges":
        num_bins = int(np.ceil(np.log2(n)) + 1)
    elif s == "sqrt":
        num_bins = int(np.ceil(np.sqrt(n)))
    elif s == "rice":
        num_bins = int(np.ceil(2 * (n ** (1 / 3))))
    else:
        num_bins = int(np.ceil(np.sqrt(n)))

    return max(MIN_BINS, min(MAX_BINS, num_bins))


def fit_elastic_constant_optimized(z_bins, g_z, counts):
    if len(z_bins) < 3:
        return np.nan, np.nan, False, {"r_squared": np.nan, "rmse": np.nan}

    try:
        z2 = np.asarray(z_bins, dtype=float).reshape(-1) ** 2
        y = np.asarray(g_z, dtype=float).reshape(-1)
        w = np.sqrt(np.asarray(counts, dtype=float).reshape(-1))

        p1, p2 = np.polyfit(z2, y, 1, w=w)
        g0 = p2
        k_f = 2 * p1

        y_pred = p1 * z2 + p2
        ss_res = np.sum(w * (y - y_pred) ** 2)
        ss_tot = np.sum(w * (y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))

        success = not (k_f < 0 or r2 < MIN_R2)
        return k_f, g0, success, {"r_squared": r2, "rmse": rmse}
    except Exception:
        return np.nan, np.nan, False, {"r_squared": np.nan, "rmse": np.nan}


def plot_gk_results(z_bins, counts, g_z, k_f, g0, bin_info, fit_stats, preprocess_info, track_id, plots_folder):
    os.makedirs(plots_folder, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(z_bins, counts, color=(0.7, 0.7, 0.9), edgecolor="none")
    ax1.set_xlabel("Δz (nm)")
    ax1.set_ylabel("No. of Events")
    ax1.set_title(f"位移变化量分布 ({bin_info['num_bins']} bins)")
    ax1.grid(True)

    x_lim = np.max(np.abs(z_bins)) * 1.1 if len(z_bins) > 0 else 1.0
    ax1.set_xlim([-x_lim, x_lim])

    ax2.plot(z_bins, g_z, "bo-", linewidth=2, markersize=6, markerfacecolor="b")
    if not np.isnan(k_f) and not np.isnan(g0):
        z_fit = np.linspace(np.min(z_bins), np.max(z_bins), 100)
        k_f_pn_per_nm = k_f * 1e12
        g_fit = g0 + 0.5 * k_f_pn_per_nm * (z_fit ** 2)
        ax2.plot(z_fit, g_fit, "r-", linewidth=2)
        ax2.legend(["数据", f"拟合 (k_f = {k_f:.3e} N/nm)"], loc="best")
    else:
        ax2.legend(["数据"], loc="best")

    ax2.set_xlabel("Δz (nm)")
    ax2.set_ylabel("自由能 G(Δz) (kT)")
    ax2.set_title(f"自由能曲线 (R² = {fit_stats['r_squared']:.3f})")
    ax2.grid(True)
    ax2.set_xlim([-x_lim, x_lim])

    fig.suptitle(
        f"轨迹 {track_id}: G0 = {g0:.3f} kT, k_f = {k_f:.3e} N/nm | 数据保留: {100 - preprocess_info['removed_percent']:.1f}%",
        fontsize=11
    )
    fig.tight_layout()

    out = os.path.join(plots_folder, f"track_{track_id:03d}_complete.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def calculate_decay_length(lmbd, n_glass, n_solution, theta):
    theta_rad = np.deg2rad(theta)
    denominator = 4 * np.pi * np.sqrt(n_glass ** 2 * np.sin(theta_rad) ** 2 - n_solution ** 2)
    return lmbd / denominator


def save_results(results_df, output_path, result_type):
    if results_df is not None and len(results_df) > 0:
        results_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"已保存{result_type}结果到: {output_path}")
    else:
        print(f"未找到{result_type}，创建空文件")
        pd.DataFrame().to_csv(output_path, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    analyze_all_cells_with_gk()