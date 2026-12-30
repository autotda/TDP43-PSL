# TDP-43 计算实验复现说明

原创代码及其文档采用 [MIT 许可证](LICENSE)。第三方数据和材料保留原有条款，详见[数据来源](DATA_SOURCES.md)。PhaSePro 仅保留建图所需的区段、变异和文献编号，不包含完整原始条目。

[![图 1：TDP-43 残基注释、M337V 建图、CTD 过滤、持久层拉普拉斯谱和静态评分](figures/Figure_1.png)](figures/Figure_1.pdf)

**图 1．计算流程。** 以 M337V 为例，展示 CTD（残基 267–414）在三个过滤阈值下的变化。蓝色矩阵仅展示残基 331–343 对应的子块，绿色直方图展示整个 CTD 的谱。静态评分等权汇总全长与 CTD 的结果。[查看论文原图 PDF](figures/Figure_1.pdf)。

## 先跑最轻量的版本

在解压后的项目根目录打开 PowerShell，使用 64 位 Python 3.11。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe reproduce.py
```

检查 `results/verified.json` 中的 `status` 是否为 `passed`。不要把随包附带的 `verification/` 当成自己的运行结果。输入文件校验失败时，请检查是否漏下载了 DCD、是否改动了 CSV 换行符。Git 上传时保留根目录的 `.gitattributes`，数据文件按原始字节保存。

默认只需要 NumPy、PyYAML。程序从数据库快照离线建图，核对 2,070 个节点和 19,407 条边，读取留存特征值重新计算得分、5,000 次重采样、权重和区间敏感性、区间内置换及整体标签精确置换。读取 8 条原始 DCD，逐帧验证中心链并从逐区间谱表重算动态得分和截断阈值统计。特征打乱以已存的 50 次结果为输入。默认不调用 PETLS 重新求谱，也不重新积分 MD。

## 重新计算谱或轨迹

以下命令中的 python 均指已激活的目标环境。完整 Python 依赖安装命令为 `python -m pip install -r environment.txt`。Windows 下 PETLS 1.0.1 还需要本机编译器、SDK 及 C++ 库，见 [Windows 编译说明](tools/WINDOWS.md)。仅做快速复核不用编译。已有可用 PETLS 环境时也可在其中运行对应的分析。

| 命令 | 内容 |
|---|---|
| `python reproduce.py --native` | 重算 280 组谱和普通图、PH 代理对照 |
| `python reproduce.py --extended` | 额外重算 11 项消融、5 档突变先验、5 种过滤与限制映射设置 |
| `python reproduce.py --feature-shuffles 50 --workers 4` | 从特征重新生成全部 50 次打乱 |
| `python reproduce.py --dcd-frames 425 --workers 4` | 从原始坐标重算全部 1,730 帧的基准谱；只抽查每条轨迹首帧时用 1 |
| `python reproduce.py --figure` | 输出计算流程图 PDF、SVG 和 PNG |
| `python reproduce.py --md-only --md-steps 2` | 只测试一个已有体系的最小化和两步积分 |

`--md-steps` 默认是 **0**，不重跑分子动力学。用 `--md-case` 指定 `data/trajectories/` 下的目录名。正步数启动 OpenMM，读取已保存的 CALVADOS 体系、初始结构与参数，并把新结果写到 `results/md/`。它不会覆盖原始 DCD，也不会自动把短程测试轨迹当作研究结果。仅运行 MD 需要 `requirements-md.txt`，无需 PETLS。

静态主结果为 M337V 50.77525027、首位频率 0.8884。末端谱的有效权重为 0.10；零权重只作为敏感性对照。动态部分的原始字段 `rna_rescue` 是早期文件标识，含义为含 RNA 条件。保存的帧号不是分钟。分组对照同时改变了箱体和浓度。

[数据来源与归属](DATA_SOURCES.md) · [实际测试记录](verification/README.md) · [英文说明](README.md)
