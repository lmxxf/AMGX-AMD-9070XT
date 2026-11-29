param([string]$BindIP='127.0.0.1')
$ErrorActionPreference='Stop'
$lab='D:\AMGX-Lab\openfoam-lab'
$rocm='C:\Strata-Lab\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel'
$env:PATH="D:\AMGX-Lab\hip-build;$rocm\bin;$rocm\lib\llvm\bin;$env:PATH"
$p=Start-Process "$lab\amgx_gpu_daemon.exe" -ArgumentList $BindIP -WorkingDirectory $lab -RedirectStandardOutput "$lab\daemon.stdout.log" -RedirectStandardError "$lab\daemon.stderr.log" -PassThru
$p.Id | Set-Content "$lab\daemon.pid"
Start-Sleep -Seconds 2
if ($p.HasExited) { throw "Daemon exited $($p.ExitCode): $(Get-Content $lab\daemon.stderr.log)" }
Write-Output "Daemon PID $($p.Id)"

Wait-Process -Id $p.Id
