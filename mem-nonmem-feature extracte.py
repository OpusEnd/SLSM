import os
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.model_selection import (
    GroupShuffleSplit, GroupKFold, ParameterSampler
)
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE, ADASYN
from datetime import datetime
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

warnings.filterwarnings("ignore")

# ========================================================================
# 用户可调节的参数区域
# ========================================================================

DATA_GROUPS = [
    {"path": r"H:\WGA\GWGA", "num_cells": 34, "prefix": "A"},
    {"path": r"J:\S-F-wga\cells-bid", "num_cells": 30, "prefix": "C"},
    {"path": r"J:\S-F-wga\cells-small", "num_cells": 32, "prefix": "D"},
]
OUTPUT_BASE_PATH = r"E:\S-F"

CATBOOST_PARAM_DISTRIBUTIONS = {
    "iterations": [100, 200, 300, 500],
    "depth": [4, 6, 8, 10],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 10],
    "border_count": [32, 64, 128, 255],
    "auto_class_weights": ["Balanced", "SqrtBalanced", None],
    "grow_policy": ["SymmetricTree", "Depthwise"],
    "min_data_in_leaf": [1, 5, 10, 20]
}

TEST_SIZE = 0.3
N_SPLITS = 5
RANDOM_STATE = 42
N_ITER = 10
OVERSAMPLE_METHOD = "SMOTE"  # 或 "ADASYN"

FEATURE_NAMES = [
    "Total_Length", "Net_Displacement", "RMSD",
    "Mean_Intensity", "Min_Intensity", "Max_Intensity", "Standard_Deviation"
    # 已去掉 "G_Parameter", "K_Parameter"
]

# ========================================================================
# 主程序
# ========================================================================

def balance_data(X, y, method="SMOTE"):
    if method == "SMOTE":
        sampler = SMOTE(random_state=RANDOM_STATE)
    elif method == "ADASYN":
        sampler = ADASYN(random_state=RANDOM_STATE)
    else:
        return X, y
    X_res, y_res = sampler.fit_resample(X, y)
    return X_res, y_res

class MembraneClassifier:
    def __init__(self):
        self.data_groups = DATA_GROUPS
        self.output_base_path = OUTPUT_BASE_PATH
        self.output_dir = self.create_output_directory()
        self.feature_names = FEATURE_NAMES
        self.best_params_ = None

    def create_output_directory(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(self.output_base_path, f"catboost_results_with_GK_binary_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        print(f"输出目录已创建: {output_dir}")
        return output_dir

    def load_all_cell_data_with_ids(self):
        all_features = []
        all_labels = []
        all_cell_ids = []
        cell_info = {}
        cell_id_counter = 0

        for group in self.data_groups:
            base_path = group["path"]
            num_cells = group["num_cells"]
            group_prefix = group.get("prefix", f"G{cell_id_counter}")

            for cell_num in range(1, num_cells + 1):
                cell_str = f"cell_{cell_num:03d}"
                membrane_path = os.path.join(base_path, cell_str, "membrane_results.csv")
                non_membrane_path = os.path.join(base_path, cell_str, "non_membrane_results.csv")
                if not os.path.exists(membrane_path) or not os.path.exists(non_membrane_path):
                    continue
                try:
                    membrane_data = pd.read_csv(membrane_path)
                    non_membrane_data = pd.read_csv(non_membrane_path)
                    if any(f not in membrane_data.columns for f in self.feature_names):
                        continue
                    if any(f not in non_membrane_data.columns for f in self.feature_names):
                        continue
                    membrane_features = membrane_data[self.feature_names].values
                    membrane_labels = np.ones(len(membrane_features))
                    membrane_cell_ids = np.full(len(membrane_features), cell_id_counter, dtype=int)
                    non_membrane_features = non_membrane_data[self.feature_names].values
                    non_membrane_labels = np.zeros(len(non_membrane_features))
                    non_membrane_cell_ids = np.full(len(non_membrane_features), cell_id_counter, dtype=int)
                    cell_features = np.vstack([membrane_features, non_membrane_features])
                    cell_labels = np.hstack([membrane_labels, non_membrane_labels])
                    cell_ids = np.hstack([membrane_cell_ids, non_membrane_cell_ids])
                    all_features.append(cell_features)
                    all_labels.append(cell_labels)
                    all_cell_ids.append(cell_ids)
                    cell_info[cell_id_counter] = {
                        "cell_name": f"{group_prefix}_{cell_str}",
                        "group": group_prefix
                    }
                    cell_id_counter += 1
                except Exception:
                    continue

        if all_features:
            X = np.vstack(all_features)
            y = np.hstack(all_labels)
            groups = np.hstack(all_cell_ids)
            return X, y, groups, cell_info
        else:
            raise ValueError("没有成功加载任何细胞数据")

    def split_data_by_cell(self, X, y, groups):
        unique_groups = np.unique(groups)
        if len(unique_groups) < 2:
            raise ValueError(f"可用细胞组不足，至少需要2组，当前: {len(unique_groups)}")

        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
        for train_idx, test_idx in gss.split(X, y, groups):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            groups_train, groups_test = groups[train_idx], groups[test_idx]

        # 缺失值填补
        imputer = SimpleImputer(strategy="mean")
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        return X_train, X_test, y_train, y_test, groups_train, groups_test

    def hyperparameter_tuning_with_catboost(self, X_train, y_train, groups_train):
        unique_groups = np.unique(groups_train)
        n_groups = len(unique_groups)

        if n_groups < 2:
            print(f"警告: 训练集细胞组数={n_groups}，无法做GroupKFold，改为默认参数直接训练。")
            model = CatBoostClassifier(
                random_seed=RANDOM_STATE,
                verbose=False,
                thread_count=-1,
                allow_writing_files=False,
                nan_mode="Min"
            )
            model.fit(X_train, y_train)
            self.best_params_ = {
                "mode": "default_no_cv",
                "reason": f"train_groups={n_groups}"
            }
            return model

        cv_splits = min(N_SPLITS, n_groups)
        if cv_splits < 2:
            cv_splits = 2

        param_list = list(
            ParameterSampler(
                param_distributions=CATBOOST_PARAM_DISTRIBUTIONS,
                n_iter=N_ITER,
                random_state=np.random.RandomState(RANDOM_STATE)
            )
        )

        group_kfold = GroupKFold(n_splits=cv_splits)

        best_score = -np.inf
        best_params = None

        print(f"开始手动随机搜索，总参数组数: {len(param_list)}，CV折数: {cv_splits}")

        for idx, params in enumerate(param_list, start=1):
            fold_scores = []

            for tr_idx, va_idx in group_kfold.split(X_train, y_train, groups_train):
                X_tr, X_va = X_train[tr_idx], X_train[va_idx]
                y_tr, y_va = y_train[tr_idx], y_train[va_idx]

                if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
                    continue

                model = CatBoostClassifier(
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    thread_count=-1,
                    allow_writing_files=False,
                    nan_mode="Min",
                    **params
                )

                try:
                    model.fit(X_tr, y_tr)
                    y_va_proba = model.predict_proba(X_va)[:, 1]
                    fold_auc = roc_auc_score(y_va, y_va_proba)
                    fold_scores.append(fold_auc)
                except Exception:
                    fold_scores = []
                    break

            mean_auc = np.mean(fold_scores) if len(fold_scores) > 0 else -np.inf

            if mean_auc > best_score:
                best_score = mean_auc
                best_params = params

            print(f"[{idx}/{len(param_list)}] mean_auc={mean_auc:.6f} | best_auc={best_score:.6f}")

        if best_params is None:
            raise RuntimeError("超参数搜索失败：没有可用参数组合")

        self.best_params_ = best_params
        print("最优参数:", self.best_params_)
        print("最优CV-AUC:", best_score)

        best_model = CatBoostClassifier(
            random_seed=RANDOM_STATE,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False,
            nan_mode="Min",
            **best_params
        )
        best_model.fit(X_train, y_train)
        return best_model

    def save_model(self, model):
        model_path = os.path.join(self.output_dir, "catboost_best_model.cbm")
        model.save_model(model_path)
        print(f"模型已保存到: {model_path}")

    def save_overall_metrics(self, model, X_train, y_train, X_test, y_test):
        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, y_train_proba) if len(np.unique(y_train)) > 1 else np.nan
        train_cm = confusion_matrix(y_train, y_train_pred)
        train_cm_df = pd.DataFrame(train_cm, columns=["预测非膜", "预测膜"], index=["真实非膜", "真实膜"])

        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_test, y_test_proba) if len(np.unique(y_test)) > 1 else np.nan
        test_cm = confusion_matrix(y_test, y_test_pred)
        test_cm_df = pd.DataFrame(test_cm, columns=["预测非膜", "预测膜"], index=["真实非膜", "真实膜"])

        importance = model.get_feature_importance()
        feature_importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importance
        }).sort_values("importance", ascending=False)

        train_cm_df.to_csv(os.path.join(self.output_dir, "训练集_混淆矩阵.csv"), encoding="utf-8-sig")
        test_cm_df.to_csv(os.path.join(self.output_dir, "测试集_混淆矩阵.csv"), encoding="utf-8-sig")
        pd.DataFrame({"AUC": [train_auc]}).to_csv(os.path.join(self.output_dir, "训练集_AUC.csv"), index=False, encoding="utf-8-sig")
        pd.DataFrame({"AUC": [test_auc]}).to_csv(os.path.join(self.output_dir, "测试集_AUC.csv"), index=False, encoding="utf-8-sig")
        feature_importance_df.to_csv(os.path.join(self.output_dir, "特征重要性排名.csv"), index=False, encoding="utf-8-sig")

        pd.DataFrame({"true_label": y_train, "pred_proba": y_train_proba}).to_csv(
            os.path.join(self.output_dir, "训练集_AUC数据.csv"), index=False, encoding="utf-8-sig"
        )
        pd.DataFrame({"true_label": y_test, "pred_proba": y_test_proba}).to_csv(
            os.path.join(self.output_dir, "测试集_AUC数据.csv"), index=False, encoding="utf-8-sig"
        )
        print("整体评估数据已保存。")

    def calculate_cell_level_performance(self, model, X, y, groups, cell_info, dataset_type="训练集"):
        cell_stats = []
        unique_cells = np.unique(groups)

        for cell_id in unique_cells:
            cell_mask = (groups == cell_id)
            X_cell = X[cell_mask]
            y_cell_true = y[cell_mask]

            if len(X_cell) > 0:
                y_cell_pred = model.predict(X_cell)
                y_cell_proba = model.predict_proba(X_cell)[:, 1]

                accuracy = accuracy_score(y_cell_true, y_cell_pred)
                precision_binary = precision_score(y_cell_true, y_cell_pred, average="binary", zero_division=0)
                recall_binary = recall_score(y_cell_true, y_cell_pred, average="binary", zero_division=0)
                f1_binary = f1_score(y_cell_true, y_cell_pred, average="binary", zero_division=0)
                auc = roc_auc_score(y_cell_true, y_cell_proba) if len(np.unique(y_cell_true)) > 1 else np.nan

                cell_name = cell_info[cell_id]["cell_name"]
                cell_stats.append({
                    "cell_id": cell_id,
                    "cell_name": cell_name,
                    "accuracy": accuracy,
                    "precision_binary": precision_binary,
                    "recall_binary": recall_binary,
                    "f1_binary": f1_binary,
                    "auc": auc
                })

        cell_performance_df = pd.DataFrame(cell_stats)
        output_path = os.path.join(self.output_dir, f"{dataset_type}_细胞级评估指标.csv")
        cell_performance_df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"{dataset_type}细胞级评估指标已保存到: {output_path}")
        return cell_performance_df

    def generate_shap_summary(self, model, X, dataset_type="测试集"):
        try:
            X_df = pd.DataFrame(X, columns=self.feature_names)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_df)

            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_df, feature_names=self.feature_names, show=False)
            plt.tight_layout()

            shap_path = os.path.join(self.output_dir, f"{dataset_type}_SHAP_summary.png")
            plt.savefig(shap_path, dpi=300)
            plt.close()
            print(f"{dataset_type} SHAP 图已保存: {shap_path}")
        except Exception as e:
            print(f"SHAP 生成失败，已跳过: {e}")

    def run_analysis(self):
        try:
            print("=" * 60)
            print("膜/非膜成分分类分析 - CatBoost (去除G/K特征)")
            print("=" * 60)

            X, y, groups, cell_info = self.load_all_cell_data_with_ids()
            X_train, X_test, y_train, y_test, groups_train, groups_test = self.split_data_by_cell(X, y, groups)

            best_model = self.hyperparameter_tuning_with_catboost(X_train, y_train, groups_train)

            self.save_model(best_model)
            self.calculate_cell_level_performance(best_model, X_train, y_train, groups_train, cell_info, "训练集")
            self.calculate_cell_level_performance(best_model, X_test, y_test, groups_test, cell_info, "测试集")
            self.save_overall_metrics(best_model, X_train, y_train, X_test, y_test)
            self.generate_shap_summary(best_model, X_test, "测试集")

            print("分析完成! 输出路径:", self.output_dir)

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            raise

if __name__ == "__main__":
    classifier = MembraneClassifier()
    classifier.run_analysis()