<#
.SYNOPSIS
  Serve Qwen3.8-Flash-Next (EXL3 3.18 bpw) on a 96 GB GPU split without a page file.

.DESCRIPTION
  serve-flash-next-4bpw.ps1 with the 3.18 bpw pack, its own prompt-slot folder and the 8-bit KV cache, which keeps the
  margin for a 64 GB GPU split (-CacheBits 0 for the 16-bit one). It takes the same parameters (except -Model and -SlotDir,
  which are set here) and the same warnings apply; see: Get-Help .\scripts\windows\serve-flash-next-4bpw.ps1 -Full

  With 64 GB given to the GPU instead of 96, pass -Blocks 14. Measured on 96 GB with the same memory limit applied
  (peak 56.6 GiB reserved, plus about 1 GiB outside it); not yet run in a real 64 GB split. The 4 bpw pack does not fit there.

.EXAMPLE
  .\scripts\windows\serve-flash-next-3bpw.ps1
.EXAMPLE
  .\scripts\windows\serve-flash-next-3bpw.ps1 -Blocks 14          # 64 GB GPU split
.EXAMPLE
  .\scripts\windows\serve-flash-next-3bpw.ps1 -DraftPolicy off -HostAddress 127.0.0.1
#>
$own = @{ Model = 'C:\models\flash-next-3p18'; SlotDir = (Join-Path $env:USERPROFILE '.kyojin\slots-flash-next-3bpw') }
if (-not ($args -match '^-Cache')) { $own.CacheBits = 8 }
& (Join-Path $PSScriptRoot 'serve-flash-next-4bpw.ps1') @own @args
exit $LASTEXITCODE
