# iTransformer 多变量时序预测

用过去 96 小时的七个变量，预测未来 96 小时的负荷与变压器油温。

滚动岭回归融合相对原版，在原测试段将 MSE 从 **0.3869 降至 0.3722（−3.80%）**，在新增段从 **0.5564 降至 0.5248（−5.67%）**。两段分别有 2,785 和 2,925 个滑动窗口，均以 3 个种子评估。

[演示文稿](ppt/itransformer-forecasting.pptx)　[原版与首轮](docs/baseline.md)　[逐次记录](benchmarks/v2/runs.csv)　[结果汇总](benchmarks/v2/summary.csv)　[依赖来源](sources.md)

## 结果图与实验示例

![原测试段和新增时段的真实值、原版及滚动融合预测曲线](docs/images/forecast-examples.png)

训练种子 11。两图均为各测试段的首窗，分别展示高压侧有用负荷和油温的未来 96 小时曲线。纵轴采用训练集标准化单位。

![原测试段与新增时段按预测步长分桶的 MSE](docs/images/mse-by-horizon.png)

每 12 个预测步长为一组，对窗口、七个变量和三个种子取均值。两张图的纵轴范围各自独立。

![七个变量的原版与滚动融合 MSE 和 MAE 对照](docs/images/error-by-variable.png)

在原测试段按变量计算 MSE 和 MAE，再平均三个种子。相邻测试窗口存在重叠。

[查看 13 页 PPT](ppt/itransformer-forecasting.pptx)。以上图片分别取自第 11、12、13 页。

## 方法

直接调用 iTransformer 原仓库的模型类，使用 ETTh1 小时数据。每隔 24 小时用最近 2,160 个目标已完整观测的窗口重估各变量的回归系数。将预测和首轮神经网络输出各取一半。模型更新只能使用预测时刻以前的数据。

原测试窗口从第 11,521 行开始预测，新增段从第 14,401 行开始。另测的按验证段拟合融合权重方案在原测试集得到 MSE 0.3877，未优于等权方案。

## 第二轮实测

三个随机种子，2,785 个重叠测试窗口，输入和预测长度均为 96 小时。

| 方法 | 测试 MSE | 测试 MAE | 更新方式 |
| --- | ---: | ---: | ---: |
| 原版 | 0.3869 | 0.4060 | 固定 |
| 首轮滞后与多尺度 | 0.3844 | 0.4038 | 固定 |
| 固定岭回归融合 | 0.3757 | 0.3911 | 固定 |
| 滚动岭回归融合 | 0.3722 | 0.3899 | 每天更新 |

### 新增时间段的 MSE 较原版下降 5.67%

另取 ETTh1 最后 3,020 小时作为预测目标，构造 2,925 个窗口。

| 方法 | 新增段 MSE | 新增段 MAE |
| --- | ---: | ---: |
| 原版 | 0.5564 | 0.5087 |
| 首轮滞后与多尺度 | 0.5463 | 0.5047 |
| 固定岭回归融合 | 0.5260 | 0.4882 |
| 滚动岭回归融合 | 0.5248 | 0.4869 |

滚动更新相对固定融合仅再降低约 0.23% 的 MSE。若无法持续更新，固定融合也能保留大部分收益。

## 复现实验

实验环境为 Windows 11、Python 3.12.4 和 RTX 3050 Laptop 4 GB。首次运行下载 ETTh1。滚动回归每次拟合只使用目标已全部观测的历史窗口。

在仓库根目录用 PowerShell 创建环境并运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

首次运行需要 Git 和网络。后续命令中的 python 均指该虚拟环境的解释器。可单独执行 `python prepare.py` 下载必要输入，使用 `--references` 可同时获取参考仓库。准备完成后，使用上述虚拟环境运行 `python reproduce.py --offline` 可离线重跑。已有首轮结果时可加 `--v2-only`。脚本会先将旧结果备份至 history。

- [run.py](run.py) 实现原版和首轮对照，[run_v2.py](run_v2.py) 实现本轮方法。
- [analyze.py](analyze.py) 从本地详细输出重算统计并检查一致性。复跑写入 results 与 results_v2，不会改写 benchmarks 下的交付快照。
- [benchmarks/v1](benchmarks/v1) 与 [benchmarks/v2](benchmarks/v2) 只保留小型记录。大文件和上游仓库由 .gitignore 排除。
- `python -m unittest discover -s tests -v` 用标准库离线检查结果快照与 PPT 结构，无需显卡或训练。GitHub Actions 运行相同检查。

首轮使用 ETTh1 前 14,400 行，训练、验证和测试分别占 8,640、2,880、2,880 小时。历史滞后为 1、2、6、12、24 小时。本轮保留原划分，另用余下的 3,020 小时测试后续时段的预测表现。

[第三方许可说明](LICENSE.md)。
