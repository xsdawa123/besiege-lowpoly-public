# Besiege 低模转换工作台

**项目作者 · [xsd](https://github.com/xsdawa123/besiege-lowpoly-public)**　｜　© 2026 xsd，保留所有权利。

> **模型适配说明**
> 本项目的生成测试以 GPT-6.3 为准。如需适配其他模型，请自行调整提示词、工具调用方式和流程参数，并重新验证生成结果。

未经许可，请勿转载或分发本项目的原创代码和文档。经许可发布时须保留作者署名及[项目来源](https://github.com/xsdawa123/besiege-lowpoly-public)。详见[使用条款](LICENSE)和[引用信息](CITATION.cff)。

将车辆网格拆成可测量的部位，用直边几何体和曲面蒙皮重建轮廓。通用工具负责网格统计、局部对照、曲面拟合和验收。每辆新车需要单独确定分件、棱线、孔口和建模方案。IS-3 提供一个可以用自备原包复跑的完整案例。

## 从哪里开始

1. 阅读[建模流程](新流程.md)和[逐部位复核](逐部位复核.md)，先检查车体、炮塔和所有独立部件。
2. 用[混合拟合](混合拟合.md)选择几何表达，按[自动验收](自动验收.md)检查轮廓、接缝和遮挡。默认预算 150 片，蒙皮厚度 10。每轮一个圆柱，假履带只用直边棱柱逐段闭合。
3. 需要试运行时可先走 [IS-3 R4 案例](cases/is3/README.md)。独立调整模型后再导出存档，生成结果保存在本地。
4. 中断后参考[运行与恢复](运行与恢复.md)。历史文档中的 D:/LPBench 对应本仓库根目录，D:/IS3Lab01 是原案例工作目录。

## 环境与验证

推荐 Windows 和 Python 3.13。渲染需要单独安装 Blender，可通过环境变量 BLENDER 指向可执行文件。Python 的曲面拟合附加依赖见 requirements-hybrid.txt。Unity 离线测试另需本机游戏和隔离测试环境。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-hybrid.txt
python -m unittest discover -s tools -p "test_*.py"
python tools/test_autoview.py
python tools/test_interfaces.py
python tools/test_parts.py
~~~

## 新车型

以下示例只做原包解析、分件扫描和初始清单。原包应含单个 OBJ。请将路径换成本机实际文件，工作目录按车型分开。

~~~powershell
python tools/begin.py start work/new-vehicle --zip "D:/inputs/new-vehicle.zip"
python tools/begin.py --help
~~~

核对 draft.json 后建立 plan.json，再进行 observe。先量取主结构，确认后补细节。新模型不得直接套用 IS-3 的分区编号和拟合参数。

## 目录

- [tools](tools) 包含通用流程、机位、分件及界面检测。[hybridfit](tools/hybridfit) 实现曲面插值、蒙皮控制参数和 XML 读写。XML 由代码构造，无需样例存档。
- [cases/is3](cases/is3) 包含案例建模、拟合参数、复跑脚本和分阶段检查。
- [research](research) 保留曲面数学与拟合实验源码。历史台架脚本可能依赖作者本机的工具路径、额外包及未随仓库提供的测试文件。
- 根目录 run.py、cases/type10.py、dual、reference、records 保留早期基准工具和流程资料。旧版依赖的冻结模型和测量数据不随仓库分发。

## 文件边界

仓库只收录源码、文档和运行配置。原始模型、游戏资源、存档、预览、运行日志和缓存留在本机。所有新数据放在受忽略的 work 目录下。旧实验脚本有固定路径，复跑请使用案例说明中的入口。
