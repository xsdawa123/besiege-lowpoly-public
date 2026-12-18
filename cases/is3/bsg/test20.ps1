$ErrorActionPreference='Stop'
$w='D:/IS3Lab01'
Set-Location D:/LPBench/tools
python -m hybridfit.unity "$w/bsg/unity20" "$w/bsg/IS-3_150_R4.bsg" *> "$w/bsg/unity20.log"
if($LASTEXITCODE -ne 0){Get-Content "$w/bsg/unity20.log" -Tail 6;throw 'unity failed'}
Set-Location "$w/bsg"
New-Item -ItemType Directory -Path normals20|Out-Null
Copy-Item normals19/probe.cs,normals19/run.ps1 -Destination normals20
Get-Content unity20/inputs.txt |Where-Object {$_ -match '^s0_1(01|03|05|07|11|13|15|17|28) '}|Set-Content normals20/inputs.txt -Encoding ascii
powershell -NoProfile -File normals20/run.ps1
if($LASTEXITCODE -ne 0){throw 'probe'}
python confirm20.py
if($LASTEXITCODE -ne 0){throw 'normal compare'}
./show20.ps1 IS-3_150_R4 src IS-3_150_R4/IS-3_150_R3_normals.glb IS-3_150_R4/IS-3_150_R4_normals.glb
