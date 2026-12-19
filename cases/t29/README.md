# T29 首上、舱盖与炮盾后方顶板回归

作者 xsd。此目录仅含同一份 T29 原网格的外观复现脚本。输入须自行准备。请在仓库根目录运行，用新工作目录，按主流程准备 Python 依赖。

```powershell
$root = (Get-Location).Path
$env:PYTHONPATH = "$root/tools"
$case = "$root/cases/t29"
python tools/begin.py start work/T29-test --zip "D:/models/T29.zip"
Push-Location work/T29-test
python "$case/plan.py"
python "$case/build.py" candidate
python "$case/readback.py" candidate
python "$case/details.py" candidate
python "$root/tools/assembly.py" . candidate/all.glb candidate/gate
Pop-Location
```

脚本检查输入顶点、面和分组顺序。只在相同输入上使用。首轮可另存经确认的履带指纹供后续核对。以上命令复现外观几何和局部诊断，完整流程仍需逐件观察和审核。assembly 会如实报告原有超差并返回 2。

## 本轮记录

首上顶部独立量中央鼓包和边肩，修正前缘搭接。左右驾驶舱盖改为外侧下倾、后缘收圆的曲边盖，各有一块观察窗。炮塔顶两盖改为沿屋脊两侧斜放的圆角盖。可动炮盾上方的固定前沿由两条直斜边构成，单侧留有凹肩和观察窗。合并后段屋面并将两侧排气管的细尾段并入主管，以维持 150 片、厚度 10。两条假履带保留各 13 片直棱柱，34 轮各一片。

按原模单位换算，在 3 毫米网格上自上向下取第一交点。仅在两版与原模各自重合处统计绝对高度差，故对舱盖另报整组投影交并比。驾驶舱盖组包含观察窗。数据为离线蒙皮回读。

| 局部 | V10 平均差 mm | V18 平均差 mm | 投影交并比变化 |
|---|---:|---:|---|
| 首上中央 | 18.17 | 7.92 | — |
| 驾驶舱盖组 | 60.87 | 12.42 | 0.774 → 0.917 |
| 炮塔双舱盖 | 45.47 | 12.07 | 0.876 → 0.931 |
| 炮盾后方固定尖脊 | 23.05 | 9.43 | — |
| 前顶板 | 14.69 | 11.03 | — |

整车 12 个原始窗口中 7 个仍超差，涉及首上两处、两侧翼板及侧面四处、炮塔侧面一处。铰链、把手、吊环和小附件仍有简化。接缝检查为离线结果，没有在游戏里验证。未生成整车存档。

## V18 独立外观存档

用户确认 V18 转档后，在案例工作目录用下列命令另建静态展示档。仅用于该版编号和四倍比例。先完成建模回读。不要把控制点错开量、钢筋半径或配重位置直接移植到其他车。审计涉及本机的 Besiege 游戏数据、UnityPy、surface_math 离线工具及 Unity 5.4 隔离环境。

```powershell
python "$case/export.py" candidate
Push-Location deliver
python -m hybridfit.unity unity T29_150_V18.bsg
python "$root/cases/is3/bsg/check_links.py" T29_150_V18.bsg
Copy-Item "$root/cases/is3/bsg/check_links.py" .
python "$root/cases/is3/bsg/vis.py"
Pop-Location
python "$case/audit_save.py"
```

保留 150 片 ID73，厚度 10。采用一块车体配重、起始块及一根零长度设置的固定钢筋。钢筋两端预期覆盖多个目标。无独立炮机、装甲配重、动力与悬挂。每侧假履带保持 13 片直棱柱，横向仅调整内侧宽度，车轮不改。顶板和孔边按可见面反推内侧厚度与中面位置，尾部一片调整局部原点以降低法线误差。施工几何与转档分开保留。对整档再查外观主动连接、支撑件包络、固定覆盖及 Unity 网格。隔离网格复算不验证游戏中的联动、材质或载入表现。
