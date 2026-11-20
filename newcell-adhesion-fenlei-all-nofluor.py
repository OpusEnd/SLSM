import os
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

# ====== 用户自定义输入输出路径（只改这里） ======
# 输入文件路径
MODEL_PATH = r'E:\S-F\catboost_results_with_GK_binary_20260519_132500\catboost_best_model.cbm'  # 模型文件
FEATURE_CSV_PATH = r'D:\Users\dell\Desktop\FIG4\DRUG_feature.csv'  # 特征文件（包含轨迹特征）
SPOTS_STATS_PATH = r'D:\Users\dell\Desktop\FIG4\DRUG_spots.csv'  # 亮点坐标统计文件

# 输出文件路径
OUTPUT_MEM_PATH = r'D:\Users\dell\Desktop\FIG4\pred_membrane_coords.csv'  # 膜成分预测坐标
OUTPUT_NON_MEM_PATH = r'D:\Users\dell\Desktop\FIG4\pred_non_membrane_coords.csv'  # 非膜成分预测坐标

# ====== 特征列名（如果CSV中列名不同，在这里修改） ======
FEATURE_NAMES = [
    'Total_Length', 'Net_Displacement', 'RMSD',
    'Mean_Intensity', 'Min_Intensity', 'Max_Intensity', 'Standard_Deviation',
    'G_Parameter', 'K_Parameter'
]

# ====== 列名映射（如果CSV中列名不同，在这里修改） ======
TRACK_COLUMN_CANDIDATES = ['Track_ID', 'TRACK_ID', 'TrackID', 'ID']
TOTAL_INTENSITY_CANDIDATES = ['TOTAL_INTENSITY', 'Total_Intensity', 'TotalIntensity', 'TOTAL INTENSITY']
MEAN_INTENSITY_CANDIDATES = ['MEAN_INTENSITY', 'Mean_Intensity', 'MeanIntensity', 'MEAN INTENSITY']
# ====================================================


def load_feature_table(path: str) -> pd.DataFrame:
    """读取特征CSV文件"""
    df = pd.read_csv(path)
    track_col = next((c for c in TRACK_COLUMN_CANDIDATES if c in df.columns), None)
    if track_col is None:
        raise ValueError(f'{path} 未找到 Track ID 列，请确保包含列名 {TRACK_COLUMN_CANDIDATES}')
    missing_features = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing_features:
        raise ValueError(f'{path} 缺少特征列: {missing_features}')
    subset = df[[track_col] + FEATURE_NAMES].copy()
    subset.rename(columns={track_col: 'Track_ID'}, inplace=True)
    return subset


def process_single_cell():
    """处理单个细胞数据（无循环）"""
    try:
        # 1. 读取特征表
        print(f"正在读取特征文件: {FEATURE_CSV_PATH}")
        cell_df = load_feature_table(FEATURE_CSV_PATH)

        # 2. 加载模型并预测
        print(f"正在加载模型: {MODEL_PATH}")
        model = CatBoostClassifier()
        model.load_model(MODEL_PATH)
        X = cell_df[FEATURE_NAMES]
        y_pred = model.predict(X).astype(int)
        y_proba = model.predict_proba(X)[:, 1]
        cell_df['pred_label'] = y_pred
        cell_df['pred_proba'] = y_proba
        print(f"预测完成，共 {len(cell_df)} 个轨迹")

        # 3. 读取亮点坐标表
        print(f"正在读取亮点坐标文件: {SPOTS_STATS_PATH}")
        spots_df = pd.read_csv(SPOTS_STATS_PATH)
        if 'TRACK_ID' not in spots_df.columns:
            raise ValueError(f'{SPOTS_STATS_PATH} 缺少 TRACK_ID 列')

        coord_cols = ['TRACK_ID', 'POSITION_X', 'POSITION_Y', 'POSITION_T']
        missing_coord_cols = [c for c in coord_cols if c not in spots_df.columns]
        if missing_coord_cols:
            raise ValueError(f'{SPOTS_STATS_PATH} 缺少列: {missing_coord_cols}')

        # 查找强度列
        total_col = next((c for c in TOTAL_INTENSITY_CANDIDATES if c in spots_df.columns), None)
        mean_col = next((c for c in MEAN_INTENSITY_CANDIDATES if c in spots_df.columns), None)

        selected_cols = coord_cols.copy()
        if total_col:
            selected_cols.append(total_col)
        if mean_col:
            selected_cols.append(mean_col)

        subset_spots = spots_df[selected_cols].copy()
        if total_col:
            subset_spots.rename(columns={total_col: 'TOTAL_INTENSITY'}, inplace=True)
        else:
            subset_spots['TOTAL_INTENSITY'] = np.nan
        if mean_col:
            subset_spots.rename(columns={mean_col: 'MEAN_INTENSITY'}, inplace=True)
        else:
            subset_spots['MEAN_INTENSITY'] = np.nan

        # 4. 合并预测结果和坐标
        merged_df = cell_df.merge(
            subset_spots,
            left_on='Track_ID',
            right_on='TRACK_ID',
            how='left'
        )

        output_cols = ['Track_ID', 'POSITION_X', 'POSITION_Y', 'POSITION_T', 'TOTAL_INTENSITY', 'MEAN_INTENSITY']

        # 5. 分离膜和非膜成分
        membrane_coords = merged_df[merged_df['pred_label'] == 1][output_cols]
        non_membrane_coords = merged_df[merged_df['pred_label'] == 0][output_cols]

        # 6. 保存结果
        membrane_coords.dropna(subset=['POSITION_X', 'POSITION_Y']).to_csv(
            OUTPUT_MEM_PATH, index=False, encoding='utf-8-sig'
        )
        non_membrane_coords.dropna(subset=['POSITION_X', 'POSITION_Y']).to_csv(
            OUTPUT_NON_MEM_PATH, index=False, encoding='utf-8-sig'
        )
        
        print(f"膜成分预测坐标已保存: {OUTPUT_MEM_PATH} (共 {len(membrane_coords)} 个点)")
        print(f"非膜成分预测坐标已保存: {OUTPUT_NON_MEM_PATH} (共 {len(non_membrane_coords)} 个点)")
        
    except Exception as e:
        print(f"处理失败: {e}")


if __name__ == '__main__':
    process_single_cell()