# IS-3 R4 复跑

> 项目作者 · xsd　｜　[Besiege 低模转换工作台](https://github.com/xsdawa123/besiege-lowpoly-public)　｜　© 2026 xsd

> **模型适配说明**
> 本项目的生成测试以 GPT-6.3 为准。如需适配其他模型，请自行调整提示词、工具调用方式和流程参数，并重新验证生成结果。

从仓库根目录运行。先安装根目录说明中的依赖，并自行准备原始模型。程序校验 ZIP 内 OBJ 的 SHA-256，若网格或分组已变，请使用新车型流程。

~~~powershell
python cases/is3/replay.py "D:/inputs/IS-3.zip" work/is3-r4
~~~

目标必须是新目录，避免覆盖已有结果。脚本在该目录内按次序重建各阶段，不会写入游戏安装路径。请为每次复跑指定新的目录。

| 输出文件，相对工作目录 | 内容 |
| --- | --- |
| bsg/IS-3_150_R4.bsg | 150 片蒙皮的静态展示存档 |
| bsg/IS-3_150_R4/back.glb | 参数回读网格，用于几何对照 |
| bsg/IS-3_150_R4/roof.json | 顶板重叠区最大穿出量及暴露点数 |
| bsg/IS-3_150_R4/shoulders.json | 两侧前肩法向采样误差 |

## 源码路线

- [replan.py](replan.py) 划分源面。[build13.py](build13.py) 生成主体、直段履带和轮组。[loft17.py](loft17.py) 重建曲面炮盾及单侧带孔挡板。
- [prepare.py](bsg/prepare.py) 调整连接点，[finish18.py](bsg/finish18.py) 重建前肩与贯通侧甲，[run19.py](bsg/run19.py) 优化侧面拼接。
- [panel20.py](bsg/panel20.py) 与 [build20.py](bsg/build20.py) 处理顶板坡度和两侧收边。[seat20.py](bsg/seat20.py) 保留优化过程，[coefficients.py](bsg/coefficients.py) 存放各版已求解的控制偏移量。复跑使用这些系数和原包重新生成几何，无需历史成车或旧存档。
- [check20.py](bsg/check20.py) 与 [shoulders.py](bsg/shoulders.py) 重测穿模和肩部误差。入口另检查各 ID 数量、车体配重恰好一个与蒙皮厚度。每次生成会刷新 GUID，比较时应核对控制参数和几何。

## 验证范围

复跑入口只覆盖离线几何和结构校验。游戏材质、运行连接和运动效果需要独立测试。其他编号脚本保留实验上下文，可能读取历史工作目录、参考模型或本机游戏文件。使用前先核对脚本的输入和输出路径。通用流程建议从仓库根目录的 README 开始。
