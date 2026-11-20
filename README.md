# 项目说明（README）

本项目包含多种细胞图像分析、特征提取与分类的Python脚本，适用于膜/非膜成分识别、单细胞序列提取、特征工程与CatBoost分类等任务。适合生物物理、细胞生物学等相关领域的数据分析。

## 目录结构
- `allspots-feature extracte.py`：批量处理细胞亮点轨迹，提取物理特征与GK参数。
- `singnal-cell-cutS-F.py`：单细胞时序序列提取，支持mask分割与配对，输出标准尺寸细胞图像。
- `adhesion-fenlei-catboost-cell-binary - SHAP.py`：基于CatBoost的细胞膜/非膜二分类，支持SHAP特征重要性分析。
- `mem-nonmem-feature extracte.py`：多组数据的膜/非膜特征提取与分类，支持过采样与参数搜索。
- `imagej track 2.py`：ImageJ轨迹数据处理脚本（请根据实际内容补充说明）。
- `newcell-adhesion-fenlei-all-nofluor.py`：加载已训练模型，对新细胞特征进行膜/非膜预测并输出坐标。
- `*.csv`：原始或中间结果数据文件。

## 主要依赖
- Python 3.7+
- numpy, pandas, matplotlib, scikit-learn, catboost, imbalanced-learn, scikit-image

## 快速开始
1. **环境准备**：
   ```bash
   pip install numpy pandas matplotlib scikit-learn catboost imbalanced-learn scikit-image
   ```
2. **数据准备**：
   - 按脚本注释说明准备输入数据（如细胞图像、mask、特征表等）。
3. **运行脚本**：
   - 逐步修改脚本中的路径和参数，运行对应的`.py`文件。
   - 例如：
     ```bash
     python allspots-feature extracte.py
     python singnal-cell-cutS-F.py
     python adhesion-fenlei-catboost-cell-binary - SHAP.py
     ```

## 典型流程
1. **单细胞分割与配对**：`singnal-cell-cutS-F.py` 生成标准尺寸的单细胞图像。
2. **亮点轨迹特征提取**：`allspots-feature extracte.py` 批量提取轨迹特征。
3. **膜/非膜分类训练**：`adhesion-fenlei-catboost-cell-binary - SHAP.py` 或 `mem-nonmem-feature extracte.py` 训练分类模型。
4. **新数据预测**：`newcell-adhesion-fenlei-all-nofluor.py` 用训练好的模型对新细胞数据进行膜/非膜预测。

## 注意事项
- 路径需根据实际数据位置修改。
- 部分脚本需先生成中间结果（如特征表、mask等）。
- 代码中部分参数可根据实验需求调整。

## 贡献与反馈
如有建议或问题，欢迎提交Issue或PR。

---

> 本README为导入GitHub时的快速说明，详细用法请参考各脚本内注释。
