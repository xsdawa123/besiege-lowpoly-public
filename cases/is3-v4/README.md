# IS-3 V4 盲测

[验收记录](验收记录.md) · [事先约定的标准](验收约定.md) · [逐机位数据](acceptance/results.json) · [Unity 几何复核](release/bench/report.json) · [重复执行差异](acceptance/repeat.json)

这里保留本车型的测量源码与测试记录。新车型按[通用流程](../../通用建模流程.md)另建测量稿，不能沿用本车的控制点。原包、模型、存档、渲染图和游戏依赖留在本地。

## 从仓库根目录复跑

安装根目录两份 requirements 的依赖。将自己的原包放在 work/IS-3.zip，输出目录必须尚未创建。

~~~powershell
python run_flow.py work/is3-v4 work/IS-3.zip cases/is3-v4/seed
~~~

查看 `work/is3-v4/run/history.json` 和 `work/is3-v4/run/selected/all.glb`。具备独立 Unity 验证台时在新目录加 `--unity`。不带该参数时只有离线几何验证。输出不含整车机械。

## 单独复算测量稿

下面命令会在单独工作目录生成原网格统计。它给本车型的测量脚本提供相对路径 work/input 和 work/inventory。

~~~powershell
$repo = (Get-Location).Path
$env:PYTHONPATH = "$repo/tools;$repo/cases/is3-v4"
New-Item -ItemType Directory -Path work/is3-survey
Push-Location work/is3-survey
try {
    python "$repo/tools/begin.py" start work --zip "$repo/work/IS-3.zip"
    python -m seed.shell_fit
} finally {
    Pop-Location
}
~~~

原始测量笔记及验收记录保留了实验时的目录名。这里的 seed 对应实验时的 blind，release/run/history.json 中工具路径已归一到仓库相对路径。
