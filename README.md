# Besiege 低模转换工作台

**项目作者 · [xsd](https://github.com/xsdawa123/besiege-lowpoly-public)**　｜　[下载完整 ZIP](https://github.com/xsdawa123/besiege-lowpoly-public/archive/refs/heads/main.zip)　｜　[使用条款](LICENSE)　｜　[引用信息](CITATION.cff)

**[汽车 OBJ 蒙皮 · 新会话从这里开始](car_skin/README.md)**　含可直接复制的任务提示、55 件练习车、截面测量、单片窗拟合、BSG 回读与同机位对照。

汽车每次导出后，按[造型自检与返修](car_skin/造型自检.md)回读存档，对照原模检查车头棱线、灯形、进气口和后肩高光。后窗下角要从两侧检查斜缝、面内扭折和反弯。整车剪影只用于核对比例和漏面。

把车辆、飞机、舰船等模型的原始网格交给能读写本地文件、执行命令和查看图片的 AI。AI 负责识别部件、量取棱线、编写建模脚本并根据对比结果返修。工具负责扫描网格、拟合蒙皮、生成同机位对照图和检查装配。**第一轮先看模型，确认外形后再单独处理游戏存档。**

> **模型适配说明**　本项目的生成测试以 GPT-6.3 为准。如需适配其他模型，请自行调整提示词、工具调用方式和流程参数，并重新验证生成结果。

[直接让 AI 开工](#直接让-ai-开工) · [没有原模先练习](#没有原模先练习) · [安装与自检](#安装与自检) · [新模型操作步骤](#新模型操作步骤) · [看图和验收](#看图和验收) · [导出与复跑](#导出与复跑) · [常见问题](#常见问题)

## V6 通用建模与修复

**新项目从 [V6 建模与修复流程](V6建模与修复流程.md) 开始。** 分区、测量和作者稿格式见 [V5 建模教材](V5建模教材.md)。没有原模也可以先做下方台阶练习。

新建模请同时执行[特征提取与局部验收](特征提取与局部验收.md)。下方台阶练习和单项工具用于熟悉操作，完整验收以 V6 为准。

1. 读入 OBJ 或包含单个 OBJ 的 ZIP，逐个核对主体、材质和相连的小件。每个主体都要有独立的局部测量。
2. 先还原轮廓、开口和承接面，再补附件和细线。对照加厚后的实际可见面，检查接缝、漏口、误封和遮挡。
3. 修订时用 `audit --baseline` 逐角对照旧稿，记录新获得和丢失的细节样本。先看预览。获准导出后，使用 `audit --save` 对照最终存档、已确认预览和原模。游戏内效果仍需实测。

独立首稿冻结后，可查[修复复盘与回归](修复复盘与回归.md)、[T29](cases/t29/README.md)和[歼-16](cases/j16-v5/README.md)。案例需自备对应原模，历史记录包含未达标项。

### 连续罩壳专用迭代

适用成对连续罩壳的任务另读[连续曲面专用流程](通用建模流程.md)。AI 先读原网格并建立每车独立的测量稿，程序再自动检查侧缝、底缘、肩部、顶板和装配后的开口。已具备原包和测量稿时，在安装两份依赖后运行以下命令。

~~~powershell
python run_flow.py work/fresh source.zip seed
~~~

输出模型在 `work/fresh/run/selected/all.glb`。完整示例见 [IS-3 V4 案例](cases/is3-v4/README.md)和[实测记录](cases/is3-v4/验收记录.md)。原始模型须自备。旧存档复核另见[回放说明](曲面存档回放.md)。

开工与返修请用[分件建模与返修决策](分件建模与返修决策.md)，按单件、整组、邻件装回和整机逐层检查。独立首稿冻结后再读[Zerouno 全程复盘](Zerouno全程复盘.md)，其中保留失败记录和未解决的偏差。

## 直接让 AI 开工

### 准备工作区和原模

1. 下载上面的项目 ZIP 并**解压**。打开能同时看到 `README.md`、`tools` 和 `cases` 的目录，例如 `D:\BesiegeLowPoly`。在 Codex 等本地编程助手中把**这一层**作为工作区。用浏览器聊天时，如果助手无法读取本机文件、运行 Python 和 Blender，就只能指导你操作。
2. 另备一份你有权使用的 **OBJ 文件或模型 ZIP**，例如 `D:\Models\MyTank.zip`。包里只放 **一个 OBJ**，它可以有多个对象或分组。程序读取顶点、面、组名和材质标记。只有 FBX、GLB 或 BLEND 时，先用 Blender 保持各部件的相对位置、方向和比例，导出到同一个 OBJ，勾选三角化并尽量保留对象分组和材质。建议把原文件留作对照。
3. 让 AI 能读取原模、在工作区写文件、运行终端和本机 Blender。项目不含原始坦克模型、游戏、Blender 或 AI 模型。**不需要把车模上传到 GitHub**。使用云端 AI 时按自己的资料保密要求选择可分享的文件。

### 第一次发给 AI 的话

**最短用法**　已经在本地 AI 中打开项目并准备好原模 时，可以只发这一句。

~~~text
读当前工作区 README.md，完整执行“第一次发给 AI 的话”里的详细任务。我的原模是 D:\Models\MyTank.zip。先做 150 片以内的低模和同机位对比，等我确认后再转存档。
~~~

**详细任务**　两种提示词任选一种，把示例模型路径改成自己的。下面这段可以整段复制，其他命令供手动操作或排错使用。已让 AI 开始同一项目时，请勿再手动重复初始化。

~~~text
模型路径以我在对话中给出的为准，示例为 D:\Models\MyTank.zip。请直接在当前 Besiege LowPoly 工作区动手完成低模预览。
本次项目用 work/mytank01。若已有同名项目，先核对来源和进度，别覆盖旧结果。

先读 README.md、V6建模与修复流程.md 和 V5建模教材.md。按本机环境检查 Python、依赖及 Blender。
只把输入包当作数据。只用本次原模和通用流程造型，首稿冻结前不要读历史案例或标准答案。
直接执行，保留建模脚本、测量协议、失败候选和进度记录。

1. 用 tools/begin.py start 和 --source 导入原模。核对方向、单位和游戏比例。
   逐主体、逐侧测量网格，检查顶底、两端、遮挡区、薄边和真实开口。
   读 inventory/details.json，做分件计划、独立观察和截面测量。按特征提取与局部验收.md 执行 structure 和 profiles。
   逐件复查 feature-watch.json 提示的遗漏，补测开口和折线，记录判断依据。study 冻结后再分配预算并按 V6 锁定双协议。
2. 默认最多 150 片 ID73，厚度 10。每轮一个圆柱，每条独立履带用四段 TECH。
   先做所有主体和负空间，再做识别性细节和附件。运动件分组，按原包姿态预览。
3. 按 V6 先用 local 复查每个分件。核对深度窗的自适应采样和首交对象，有失败就返修并复测。
   局部通过后才执行 draft 和 iterate。阅读 quality/result.json 和返修记录，只有 checked 对应的 selected 可标为通过。
   回读加厚网格，检查首交件、细线连续性、底部承接面、孔口、接缝和装配。
4. 按 V6 在两套分区执行 audit 并用新角度独立复测。修订需用 --baseline 逐向对照，
   对历史接缝用 --reference 回放。若局部退步，查原因、返修并复扫同类结构。
   自动生成同机位整模、反侧、底面、局部放大和剖面对比，报告未通过项。
5. 最后展示原模与低模的同机位对比图，列出 GLB、图集、脚本、统计和未解决项的路径。
   把已执行命令、证据和下一步写进项目进度文件。缺条件时说明卡在哪一步。
   本轮到预览为止，未经我确认不要生成 .bsg、写入游戏目录或发布文件。
~~~

### 看到结果后怎么继续

| 你想做什么 | 可以直接发给 AI 的话 |
| --- | --- |
| 局部需要返工 | 请保留当前版。重新隔离并测量右侧炮根及相邻装甲，对照原网格的正反斜视和横截面，检查开口是否贯通、有无槽底。修完用新目录重做局部和整装验证。 |
| 额度用完、换 AI 或重启 | 请读工作区 README、`work/mytank01` 下的进度记录、输入哈希和最新报告，区分已验证、待复核和失败项。从最后一个有效步骤继续，不要重新 start 或沿用过期报告。 |
| 模型已经满意 | 请锁定我确认的 GLB 和对应蒙皮参数，先检查该车型是否有完整导出器，再按本页“导出与复跑”单独制作静态展示存档。回读比较后给出 .bsg 路径、蒙皮数和仍需游戏实测的项目。 |

## 没有原模先练习

把下面的任务发给 AI 就能试跑。[练习脚本](examples/first_run.py) 在本机创建一个有偏置台阶的底座。两个部件容易量，顶视能看出台阶偏向哪一侧。它只演示工作流，真实车辆需要重新划分和建模。

~~~text
按 README 安装与自检。用 examples/first_run.py observe work/demo01 创建练习。
打开图集，核对两个部件的边界、接触面和台阶方向，逐项填写 source/review.json。
完成两条记录后运行 tools/begin.py check work/demo01，通过后用 examples/first_run.py build work/demo01 建模。
将 README 后面的 $job 换为 work/demo01，从装配检查开始完成混合拟合、复核和独立机位验证。
请展示台阶对照图和两片蒙皮的记录。只做练习，不要导出游戏存档。
~~~

手动练习时，先完成下一节安装。在仓库根目录运行下面这组命令，再打开图集。**建模前必须完成原件复核**，具体字段见[第 2 步](#第-2-步-分件和观察)。

~~~powershell
$job = 'work/demo01'
& $py examples/first_run.py observe $job
Start-Process "$job/source/atlas.html"
~~~

在 `work/demo01/source/review.json` 的 `parts` 数组中，第一行记录对应底座。下面展示复核思路。请先对照自己的图片和测量值，保留原文件的外层结构、`manifest` 和第二条记录。

~~~json
{
  "id": 0,
  "name": "base",
  "status": "observed",
  "observation": "底座为等截面的实心长方体，两端垂直，无通孔。",
  "dimensions": "X 从 -2 到 2，Y 从 0 到 1，Z 从 -1 到 1，棱线成直角。",
  "interfaces": "顶面 Y=1，负 X 半边支承台阶，正 X 半边外露。",
  "tradeoff": "用一片直边四棱柱保留六个平面。",
  "evidence": ["0.png", "cut0.png", "measure.json"]
}
~~~

自行复核第二条台阶记录，两个部件都完成后运行下列命令。`build` 会先执行 `check`，有待审项会停止。成功后直接跳到[第 4 步](#第-4-步-装配和混合拟合)。

~~~powershell
& $py examples/first_run.py build $job
~~~

**自查答案**　底座长宽高为 4 × 2 × 1，台阶为 2 × 2 × 0.5。Y 轴向上，台阶覆盖 X 从 −2 至 0 的半边，两件在 Y = 1 处接触。这里的尺寸是原模单位。两件都是实心长方体，所以练习可以直接使用边界建模。车辆斜甲、开口和圆弧都需要更多测量。

## 安装与自检

以下示例针对 **Windows 64 位、Python 3.13、Blender**，使用 PowerShell。请先安装 Python 和 Blender。**每次打开新终端**都先切到仓库根目录，重新设置 `$py`、`$env:BLENDER` 和项目路径变量。用自己的安装位置替换示例路径，Blender 要指向 `blender.exe`。

~~~powershell
Set-Location 'D:\BesiegeLowPoly'
$env:PYTHONUTF8 = '1'
$env:BLENDER = 'D:\steam\steam1\steamapps\common\Blender\blender.exe'
$py = '.\.venv\Scripts\python.exe'
Test-Path .\tools\begin.py
Test-Path $env:BLENDER
py -3.13 --version
~~~

前两个检查都应显示 `True`。第一次安装时在同一个窗口继续。没有 `py` 启动器时，先确认 `python --version` 是 3.13，再把 `py -3.13` 换成 `python`。后续直接调用虚拟环境里的解释器，不必激活环境或更改执行策略。

~~~powershell
py -3.13 -m venv .venv
& $py -m pip install -r requirements.txt -r requirements-hybrid.txt -r requirements-views.txt
& $py -m pip check
& $py tools/begin.py --help
~~~

混合拟合的依赖包括较大的 Torch 安装包。等待安装结束后再运行下面的检查。`pip check` 检查依赖关系，后三个脚本验证自动机位、接缝和分件复核。`test_parts.py` 会调用本机 Blender。

~~~powershell
& $py -m unittest discover -s tools -p 'test_*.py'
& $py tools/test_autoview.py
& $py tools/test_interfaces.py
& $py tools/test_parts.py
~~~

预期看到单元测试 `OK` 和三个脚本各自的 `PASS`。测试会故意提交漏件和重复分配，出现 `Rejected` 后仍输出 `PASS` 属于正常结果。运行某条命令后可用 `$LASTEXITCODE` 查看退出码。非零时先查日志，逐条解决，避免把未完成的步骤当成成功。

## 新模型操作步骤

新项目使用 [V6 第 1 到 5 步](V6建模与修复流程.md)，其中提供从扫描、分区、建模到同机位对照及存档回读的完整命令。下文五步保留给台阶练习和旧版直棱柱工作区。完成练习只代表基础工具能运行。

下面用同一个 `$job` 串起各阶段。`work` 是本机工作目录，原始素材、依赖环境、生成结果不会随项目下载提供。先保留已知好版本，每次重新建模、重新拟合或更换测量方案时用新目录。

### 第 1 步 扫描原模

~~~powershell
$job = 'work/mytank01'
& $py tools/begin.py start $job --zip 'D:\Models\MyTank.zip'
Get-Content "$job/input/bounds.txt" -Encoding UTF8
~~~

| 先看哪个文件 | 让 AI 回答什么 |
| --- | --- |
| `input/input.json`、`input/bounds.txt` | 源文件哈希、分组和尺寸是否正确？哪一轴向前、向上？ |
| `input/mesh.npz`、`inventory/faces.npz` | 每个三角面属于哪个原始组、连通块和折面？ |
| `inventory/islands.json`、`inventory/patches.csv` | 有没有并进大组的小件、内部件，或原本是一个实体却被切成多个组的情况？ |
| `draft.json` | 哪些原始组要拆分、哪些可以合并？分件草稿需要复核后另存为 `plan.json`。 |

### 第 2 步 分件和观察

让 AI 在 `$job` 中准备下表的文件。请参照[逐部位复核](逐部位复核.md)与[自动验收](自动验收.md)中的字段示例，按本次网格填写，示例编号和坐标不能直接套用。

| 文件 | 要填的内容 |
| --- | --- |
| `plan.json` | 给部位命名，用从 0 开始的 `group`、`island`、`patch` 或 `face` 选择源面。所有源面刚好归属一次。左右假履带分别写 `"role": "track"`。 |
| `layers.json` | 将分件表的行号分给车体、炮塔等主体，完整且不重叠。 |
| `interfaces.json` | 给关键接缝、实底槽和真实开口设测量窗口，登记相邻件、采样方向、范围和容差。要包含可能遮住缝隙的部件。 |
| `regions.json`、`focus.json` | 按源网格坐标标出分区统计和局部放大的区域。未配置时不能凭全局评分宣称局部通过。 |

~~~powershell
& $py tools/begin.py observe $job --pixels 192
Start-Process "$job/source/atlas.html"
~~~

图集中每一项都要看。结合 `source/measure.json`、截面文件和编号图片，逐项编辑 `source/review.json`。保持自动生成的编号、名称和校验信息。原件图集里 `candidate` 行为空是正常的，此时只看 `source` 行，等 `compare` 生成候选图后再判断叠图。看不到某一面时先隐藏遮挡物或补测剖面。

- `observation` 写观察到的形状和左右差异，`dimensions` 写测得的坐标、尺寸、角度、折线位置。
- `interfaces` 写相邻件、接触面与开口，`tradeoff` 说明打算用多少片、保留或简化什么。
- `evidence` 用**相对于这份复核文件所在目录**的真实证据路径。缺截面或无射线命中时要有补充证据。完成一项才把该项 `status` 从 `pending` 改为 `observed`。

~~~powershell
& $py tools/begin.py check $job
~~~

### 第 3 步 让 AI 编写本车的建模脚本

`check` 检查记录。这里需要 AI 根据测量结果写代码，例如 `work/mytank01/build.py`。仓库没有一条可直接替所有新车生成准确低模的命令。

1. 参考 [Scene 构造方法](tools/geometry.py) 和[练习脚本](examples/first_run.py)。用 `Scene(项目路径 / "input")` 读取网格，按实际分层设置 `layer` 和 `section`。将仓库的 `tools` 目录加入脚本的模块搜索路径，保证从仓库根目录可运行。
2. 斜面用共享边线和棱柱，轮子用圆柱，曲面按[混合拟合](混合拟合.md)保留控制参数。先量完各主体，再从预算中安排附件。两边分别检查，避免把瞄准镜一侧的开口镜像到另一侧。
3. 用 `Scene.save` 输出 `v01/all.glb` 和 `v01/units.json`。将节点名如 `part_000` 写入 `plan.json` 对应行的 `units` 数组，允许有说明的省略项写 `[]`。核对节点名、层、角色和来源。只增加 `units` 不会使原件复核失效。
4. 新履带按 TECH 每条独立带四段生成。仅复核旧版直棱柱时，每侧假履带用 [tracks.segments](tools/hybridfit/tracks.py) 计算逐段闭合的直边截面。拟合前记录原始段数及八角点，拟合后核对 `track-baseline.json`。不能用整体圆带替代。

### 第 4 步 装配和混合拟合

确认原件复核完成、候选模型和上面的映射文件齐全后再执行。`$base` 指首轮低模，不能填高面数原模。`--factor` 是每个原模长度单位对应的游戏单位数，示例值为 2.5。建模与导出的比例必须一致，已有控制参数时不要直接改比例。

~~~powershell
$base = "$job/v01/all.glb"
& $py tools/assembly.py $job $base "$job/v01/gate" --budget 150
~~~

查看 `v01/gate/result.json`，若有报错先修模型或映射。单一静态外形要检查闭合、正体积和接口。独立运动件要另按结构验证，不能为了通过检测把设计中的空隙封死。

~~~powershell
& $py tools/begin.py hybrid $job --model $base --report hybrid01 --budget 150 --factor 2.5
$fit = "$job/hybrid01"
$model = "$fit/model/all.glb"
~~~

从现在起使用 **`$fit` 作为项目、`$model` 作为模型**。拟合会生成新的分件映射。`hybrid.json` 记录前后片数、取舍与回退，`model/skins.json` 保存控制参数。若轮廓或接缝退步，保留原几何可能更合适。只有 `rejected.json` 时要先排查失败原因。

### 第 5 步 对比与验收

~~~powershell
& $py tools/begin.py compare $fit --model $model --report review01 --pixels 192
Start-Process "$fit/review01/atlas.html"
~~~

逐项复核 `review01/review.json`。字段同原件阶段，状态改用 `kept`、`simplified`、`omitted` 或 `pending`。简化和省略要写明损失及理由。检查 `review01/interfaces/results.json` 及差异图，重点看长窄缝、有底凹槽、悬空和错误补平。复核完成后再运行下面两条命令。

~~~powershell
& $py tools/begin.py finish $fit --model $model --report review01 --budget 150
& $py tools/begin.py inspect $fit --model $model --report blind01 --seed holdA83
~~~

`finish` 必须与 `compare` 共用报告名。`inspect` 单独使用新目录和未参与调整的字母数字种子，由程序按当前网格选机位。若有用户确认过的基准 GLB，可在 `inspect` 后追加 `--reference 'D:\Models\approved.glb'`。缺少基准时只能根据实测值和图像对照判断。

## 看图和验收

可以让 AI 把下面三项直接展示在对话里。表中的路径以 `$fit` 为起点，练习示例对应 `work/demo01/hybrid01`。

| 文件 | 怎么看 |
| --- | --- |
| `blind01/views/preview.png`、`overall.png` | 先看原模与候选的同机位全图。检查长宽高、方向、上下面轮廓，以及左右装甲的差异。 |
| `review01/atlas.html`、`review01/interfaces/results.json` | 按部位查看原件、候选、叠图和切片。对接缝看深度与缺料、多料，不能只看轮廓重合。 |
| `model/all.glb`、`model/skins.json`、`hybrid.json` | 用 Blender 打开 GLB 旋转检查底面和掠射角。核对 `after` 片数、拟合取舍，以及参数记录与 GLB 是否来自同一版。 |

有局部区域时查看 `blind01/views/local*.png`，有剖视时查看 `sections.png`。练习完成后应看到 `HYBRID 2 -> 2`、`Review ledger complete for 2 units`，装配检查的 `flags` 为空，两个直角实体仍各占一片。体积相同也要核对偏置方向。

**不满意时怎样改**　把问题位置、查看方向和预期形状告诉 AI，要求它回到原网格复量。保留 `v01`，下一轮创建 `v02`、`hybrid02`、`review02` 和 `blind02`，换一个独立种子。原始输入、分件归属或测量规则变动时重建项目，避免旧证据混入新版本。

## 导出与复跑

### 新车型先确认预览

`finish` 完成复核记录和已配置检查，**不会生成整车存档**。默认上限 150 指 ID73 外观蒙皮数，ID71 控制点、ID72 边和其他结构块另计。`model/skins.blocks.xml` 仅含外观块，直接改后缀无法得到完整车辆。

确认外形后，把以下文字连同**确认版目录**交给 AI。通用工具提供参数和块数据，完整存档还需要适合该车型的装配脚本。仓库里的 IS-3 案例只适用于配套网格。

~~~text
我确认的版本位于 work/mytank01/v2。请先核对 all.glb、skins.json、skins.blocks.xml
和对应分区协议的版本、比例及蒙皮数量，另建导出目录。
检查当前车型是否已有整车导出脚本。如果没有，参考 cases/is3/bsg/export17.py 的
XML 写法，为本车单独设计装配，不能移植 IS-3 的坐标、配重尺寸、编号映射或拟合系数。
从已确认的控制参数生成外观，保留曲边和厚度 10，禁止对预览 GLB 逐三角面重新建片。
静态展示车体只用一个 ID35 车体配重，另列其他结构块，检查误连、漂浮和外观超界。
按 V6 用 audit --save 回读 .bsg，与批准版同机位比较，报告各类块数、检查结果、风险和输出路径。
缺控制记录、装配或验证条件时说明缺项，不得把 XML 片段冒充存档，不能声称已在游戏验证。
~~~

### 复现仓库中的 IS-3 R4

只有持有匹配原包的人才需要走这条独立路径。脚本核对 ZIP 内 OBJ 的内容哈希。同名文件、重新导出的模型也可能无法匹配。若没有对应原包，请使用上面的台阶练习，或按新车型步骤制作自己的模型。

~~~powershell
& $py cases/is3/replay.py 'D:\Models\IS-3.zip' work/is3-r4
~~~

成功时终端显示 `Verified IS-3 R4`。查看 `work/is3-r4/bsg/IS-3_150_R4.bsg` 和相邻的 `IS-3_150_R4/back.glb`。这是静态展示案例，脚本在工作目录生成结果并进行离线复核。不会自动写入游戏，行驶、炮塔运动和实际游戏连接需要另测。详见 [IS-3 案例说明](cases/is3/README.md)。

## 常见问题

| 现象 | 处理办法 |
| --- | --- |
| AI 只给我一段代码，没有生成文件 | 确认它能操作已解压的工作区、终端和 Blender。要求它实际运行第一步，返回 `input/input.json` 路径和组数。只发网页链接无法让云端助手读取本机模型。 |
| 找不到 `tools/begin.py`、Python 或 Blender | 用 `Get-Location` 检查目录。进入包含 `tools` 的解压内层，重新设置 `$py` 和 `$env:BLENDER`，用 `Test-Path` 分别验证。 |
| `ModuleNotFoundError` | 检查安装和执行是否都用 `& $py`。确认两个依赖文件都已装完，再运行 `& $py -m pip check`。 |
| 解析返回 `ValueError: []` 或列出多个 OBJ | 检查传入的是模型 ZIP。包内所有子目录合计应只有一个 OBJ，项目源码 ZIP 不能当模型输入。 |
| `Use a fresh project`、`FileExistsError` | 上次生成的目录仍在。续跑先核对进度，新一轮换目录或报告名，不要直接删掉已确认版。 |
| `Pending or invalid`、退出码 2 | 按输出中的部位名查实际缺项和证据路径。也可能是接口或对照超限。打开报告，补测或返修后重跑。 |
| `Stale review`、`unmapped model` | 核对来源、分件表、GLB 节点名和 `units.json`。混合拟合后要用新项目与新映射。不要手改哈希跳过检查。 |
| `ambiguous up sign` | 相机推测的上下方向有歧义。核对支撑面和正反角，必要时按[自动验收](自动验收.md)在项目中用 `frame.json` 指定 `up` 和 `front`。台阶练习中 `up` 是 `[0,1,0]`。 |
| `No approved baseline` | 还没有用户确认过的基准。图像和测量仍可供检查，不能据此宣称模型已获认可。 |
| AI 在找 `D:/LPBench` 或旧车型文件 | 历史文档中的 LPBench 指本仓库根目录。新车型从 `tools/begin.py` 进入，根目录 `run.py` 和旧实验脚本可能依赖未发布的数据。 |

## 深入阅读

- [建模经验手册](建模经验手册.md) · [存档接边复核](存档接边复核.md) · [存档接缝修整](存档接缝修整.md) · [试验记录模板](经验试验模板.md)

- [新流程](新流程.md) · [逐部位复核与接口格式](逐部位复核.md) · [混合拟合与假履带](混合拟合.md) · [自动验收](自动验收.md)
- [运行与恢复](运行与恢复.md) · [通用工具](tools) · [曲面与蒙皮实现](tools/hybridfit) · [历史研究脚本](research)

© 2026 xsd，保留所有权利。经许可发布本项目的原创代码、文档或改编版本时须保留作者署名和[项目来源](https://github.com/xsdawa123/besiege-lowpoly-public)。署名不代替许可，具体见 [LICENSE](LICENSE)。
