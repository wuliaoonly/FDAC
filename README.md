# FDAC: Structured Functional–Dynamic Connectome Learning for Auxiliary-Metadata-Free Cross-Site Prediction of Major Depressive Disorder

本包对应论文工作稿 V25.5 的 FDAC V06。V06 实现在 ABD/fdac_v50.py，包含 FCE 静态编码、Raw 与 Norm 多时滞分支、DGDI 疾病引导交互、岭惩罚逻辑回归及源内概率校准。原实验代码和冻结哈希清单按原目录复制。新增的 ABD/run_v06_local.py 调用原训练函数，提供本地入口。

## 1 准备环境和数据

在仓库根目录打开 PowerShell。建议使用 Python 3.11 虚拟环境。主模型和切空间基线用 CPU。PyTorch 也用于历史模块的导入。运行神经基线时可使用已配置 CUDA 的 PyTorch。

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\ABD\requirements-fdac.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
~~~

原工作区的主队列输入可用 ABD/private_data/fdac_rest_mdd_roi90.zip，或原项目 data/raw 下的 REST-meta-MDD 非 GSR ROI MAT 文件。本包里的 data/atlas 是外部预处理用的 AAL90 图谱。主队列影像数据、逐人标签及逐人预测保存在原工作区的受限数据与运行归档中。

## 2 本地运行 V06 和匹配静态模型

把示例路径换成你自己的目录。只跑一个外折仍需加载并核对完整源队列。去掉 --sites S2 会依次运行全部 22 折。每次选一个新的输出目录。

~~~powershell
$RestZip = 'E:\你的项目\ABD\private_data\fdac_rest_mdd_roi90.zip'
$RestMat = 'E:\你的项目\data\raw'
Set-Location .\ABD
& $Python .\run_v06_local.py --raw $RestZip --sites S2 --models V06 A01 --output .\runs\local-v06-s2
~~~

A01 是同样本、同正则、同校准的 FCE 静态骨干。输出包含 fold_metrics.csv 和 site_macro.csv，按站点等权计算 AUROC、AUPRC、NLL 和 Brier。完整 22 折使用冻结的样本和分折哈希。只运行部分站点时，complete_strict22 为 False。原始启智入口保留为 start_fdac_v50.py。

## 3 同协议基线和模型验证

以下命令继续在 ABD 目录执行。全量训练可省略 --sites S2。运行 FDSyn-GNN 或 FCE + BiGRU 前，先执行下方的上游源码准备命令。脚本从官方仓库获取指定提交，并核验两份必需文件的哈希。GraphCorr 所需的离线作者源码及许可位于 ABD/runs/fdac-matched-baselines/upstream/GraphCorr，可用同一脚本的 --models GraphCorr 运行。下列 FDSyn 入口的全量运行复用历史 S1 结果，其余站点可重新训练，原评估说明收录在结果包。

~~~powershell
# 切空间和对数欧氏静态逻辑回归
& $Python .\run_fdac.py --raw-dir $RestMat --out .\runs\local-static --workload baselines --groups STRICT --sites S2 --models TangentFC_LR LogEuclidean_Tuned

# FDSyn-GNN 和 FCE + BiGRU 的上游源码（只需准备一次）
& $Python .\prepare_fdsyn_upstream.py

# FCE + BiGRU，实验编号 D2，已有可用 CUDA 环境时可改为 --device cuda
& $Python .\start_fdac_supplement_neural.py --platform local --device cpu --models D2 --sites S2 --raw $RestZip --output .\runs\local-d2 --max-minutes 0

# 适配版 FDSyn-GNN，使用全部 MAT 输入
& $Python .\start_fdac_matched_baselines.py --models FDSyn --sites S2 --device cpu --raw $RestMat --output .\runs\local-fdsyn

# 疾病先验检验，使用全部 MAT 输入
& $Python .\start_fdac_prior_specificity.py --raw $RestMat --output .\runs\local-prior
~~~

start_fdac_supplement.py 的 A、BC、D6 分别对应分支消融、机制/编码对照和时间反转。start_fdac_mechanism.py 以及 fdac_n_static.py、fdac_n_dynamic.py 对应贡献分解和稳定性。保留的这些实验入口使用原启智环境。ABD/runs 下的 compare_*.py 为原归档复核脚本，需要原始实验归档及相应目录结构。

## 4 外部队列验证 D7

如已有 ds002748_aal90_linear140.npz，连同同目录的 ds002748_provenance.json 一起使用。原工作区在 ABD/runs/fdac-supplement/D7 下保存了这两个文件。外部目标数据用作评价，拟合与校准仍来自 REST-meta-MDD。D7 原入口会输出带逐人预测的结果归档。

~~~powershell
$D7Input = 'E:\你的项目\ABD\runs\fdac-supplement\D7\ds002748_aal90_linear140.npz'
& $Python .\start_fdac_supplement_d7.py --local-source $RestZip --local-target $D7Input --local-output .\runs\local-d7
~~~

若从 fMRIPrep 衍生文件重做 D7 输入，安装 nibabel 和 nilearn，将 ds002748 v1.0.5 的 BIDS 数据放在包根目录 data/external/openneuro_ds002748，将对应 fMRIPrep 25.2.5 衍生文件放在 outputs/external_ds002748/fmriprep，再运行 ABD/runs/fdac-supplement/D7/prepare_d7.py。片段选择和线性插帧代码均在该脚本中。
