Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class WinCap {
  [DllImport("user32.dll")] public static extern IntPtr FindWindow(string c, string w);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n);
  public struct RECT { public int L; public int T; public int R; public int B; }
}
"@
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$proc = Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like "*Mario*" } | Select-Object -First 1
if (-not $proc -or $proc.MainWindowHandle -eq 0) { throw "window not found" }
$h = $proc.MainWindowHandle
Write-Output "pid=$($proc.Id) title=$($proc.MainWindowTitle) hwnd=$h"
[WinCap]::ShowWindow($h, 9) | Out-Null
[WinCap]::SetForegroundWindow($h) | Out-Null
Start-Sleep -Milliseconds 500
$r = New-Object WinCap+RECT
[WinCap]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.R - $r.L
$hh = $r.B - $r.T
if ($w -lt 50 -or $hh -lt 50) { throw "bad rect $w x $hh" }
$b = New-Object System.Drawing.Bitmap $w, $hh
$g = [System.Drawing.Graphics]::FromImage($b)
$g.CopyFromScreen($r.L, $r.T, 0, 0, (New-Object System.Drawing.Size($w, $hh)))
$out = Join-Path $PSScriptRoot "..\docs\dashboard.png"
New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null
$b.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$b.Dispose()
Write-Output "saved $out ${w}x${hh}"
