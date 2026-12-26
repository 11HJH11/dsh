$ErrorActionPreference = "SilentlyContinue"
$work = "C:\Users\Administrator\Desktop\dsh-harness"
$trace = "$work\hb_trace.jsonl"
if (Test-Path $trace) { Remove-Item $trace -Force }
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "D:\下载\harness-bench.exe"
$psi.Arguments = 'run --data-id websearch-bench@v1 --rerun -- "C:\Users\Administrator\Desktop\dsh-harness\.venv\Scripts\dsh.exe"'
$psi.RedirectStandardInput=$true; $psi.RedirectStandardOutput=$true; $psi.RedirectStandardError=$true; $psi.UseShellExecute=$false
$psi.WorkingDirectory=$work
$psi.EnvironmentVariables["HARNESS_BENCH_ALLOW_INSPECTION"]="1"
$p=[Diagnostics.Process]::Start($psi)
$p.StandardInput.WriteLine("y")
$done=$false
for($i=0;$i -lt 40;$i++){
  Start-Sleep -Seconds 2
  if($p.HasExited){ $done=$true; break }
}
$out=$p.StandardOutput.ReadToEnd(); $err=$p.StandardError.ReadToEnd()
"=== runner exited=$done code=$($p.ExitCode) ==="
"=== STDOUT ==="; $out
"=== STDERR ==="; $err
"=== TRACE: $(Test-Path $trace) size=$((Get-Item $trace -ErrorAction SilentlyContinue).Length) ==="
