$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$dir=Join-Path $root 'work\surface_math\bench'
$game='E:\SteamLibrary\steamapps\common\Besiege\Besiege_Data\Managed'
$src=Join-Path $root 'work\spring11'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
if (!(Test-Path "$dir\Bench_Data")) {
    Copy-Item "$src\Bench_Data" -Destination $dir -Recurse
    Copy-Item "$src\Bench.exe" -Destination $dir
}
$m="$dir\Bench_Data\Managed"
function Get-ProbeDigest([string]$Path) {
    $algorithm = [System.Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash([IO.File]::ReadAllBytes($Path))) }
    finally { $algorithm.Dispose() }
}
if ((Get-ProbeDigest "$m\Assembly-CSharp.dll") -ne (Get-ProbeDigest "$game\Assembly-CSharp.dll")) {throw 'Mismatched game assembly'}
Copy-Item "$game\BesiegeNodeOpt.dll" -Destination $m -Force
$argsList=@('/noconfig','/nologo','/nostdlib+','/target:library',"/out:$m\Assembly-UnityScript.dll","/r:$m\mscorlib.dll","/r:$m\System.dll","/r:$m\System.Core.dll","/r:$m\UnityEngine.dll","/r:$m\Assembly-CSharp.dll","/r:$m\Assembly-CSharp-firstpass.dll","/r:$m\UnityEngine.UI.dll","$PSScriptRoot\probe.cs")
& 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe' @argsList
if ($LASTEXITCODE) {throw 'Compilation failed'}
Set-Content -LiteralPath "$dir\results.txt" -Value '' -Encoding ascii
$pr=Start-Process -FilePath "$dir\Bench.exe" -ArgumentList '-batchmode -nographics -nologos -logFile probe.log' -WorkingDirectory $dir -WindowStyle Hidden -PassThru
if (!$pr.WaitForExit(60000)) {$pr.Kill(); throw 'Probe timed out'}
if ((Get-Content "$dir\results.txt" -Tail 1) -ne 'done') {
    Get-Content "$dir\results.txt" -Tail 12
    Get-Content "$dir\probe.log" -Tail 25
    throw 'Incomplete probe'
}
Get-Content "$dir\probe.log" -First 1
