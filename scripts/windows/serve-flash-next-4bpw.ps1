<#
.SYNOPSIS
  Serve Qwen3.8-Flash-Next (EXL3 4.05 bpw) on a 96 GB GPU split without a page file: OpenAI-compatible API, bearer token, 128K context.

.DESCRIPTION
  Same shape as serve-flash-next.ps1, but starts tools/qwen/serve.py through probes/released_backing.py (EXPERIMENTAL): with
  96 GB given to the GPU and no page file, Windows cannot back the model's GPU memory, so the launcher releases that backing.
  Do not sleep, hibernate or close the lid while the server runs: that can corrupt data, reset the driver or crash Windows.
  - Listens on 0.0.0.0 (-HostAddress 127.0.0.1 for this PC only). Every route except GET /health needs
    `Authorization: Bearer <token>`. Token: -Token, else -TokenFile (shared with serve-flash-next.ps1; created if missing).
  - Context 131072 tokens, 16-bit (uncompressed) KV cache, `mix` drafting, no vision. Thinking off unless the request turns it on.
    -CacheBits 8 packs the KV cache: about 1.2 GiB less GPU memory.
  - -CheckpointGB 0.25: host cache for reusing earlier prompts. The server default of 1 GiB ran Windows out of memory.
  - Refuses to start with less than 12.5 GiB of free commit (close Steam, browsers, other large programs) or with sleep or
    hibernation enabled; -Force skips both checks.
  - Stop with -Stop from another terminal.

.EXAMPLE
  .\scripts\windows\serve-flash-next-4bpw.ps1
.EXAMPLE
  .\scripts\windows\serve-flash-next-4bpw.ps1 -Thinking -Effort low -HostAddress 127.0.0.1
.EXAMPLE
  .\scripts\windows\serve-flash-next-4bpw.ps1 -Stop
#>
[CmdletBinding()]
param(
    [string]$Model        = 'C:\models\flash-next-4p05',
    [int]   $Port         = 8000,
    [int]   $Ctx          = 131072,
    [string]$HostAddress  = '0.0.0.0',
    [string]$Token        = '',
    [string]$TokenFile    = (Join-Path $env:USERPROFILE '.kyojin\flash-next-token.txt'),
    [string]$ModelId      = 'qwen3.8-flash-next',
    [string]$SlotDir      = (Join-Path $env:USERPROFILE '.kyojin\slots-flash-next-4bpw'),
    [ValidateSet('off', 'mix', 'mtp')]
    [string]$DraftPolicy  = 'mix',
    [ValidateSet(0, 8)]
    [int]   $CacheBits    = 0,        # 0 = 16-bit, uncompressed
    [ValidateSet('low', 'medium', 'xhigh')]
    [string]$Effort       = 'medium',
    [int]   $MaxReply     = 16384,
    [double]$CheckpointGB = 0.25,
    [int]   $Blocks       = 20,       # 4 GiB blocks of GPU memory the launcher reserves and releases
    [switch]$Thinking,
    [switch]$OpenFirewall,
    [switch]$Force,
    [switch]$Stop
)

$ErrorActionPreference = 'Stop'

function Get-ReleasedServer {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -like '*released_backing.py*'
}

if ($Stop) {
    $running = @(Get-ReleasedServer)
    $running | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Write-Host $(if ($running.Count) { 'Server stopped.' } else { 'No server was running.' })
    exit 0
}

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$py   = Join-Path $repo '.venv-win\Scripts\python.exe'
$sdk  = Join-Path $repo '.venv-win\Lib\site-packages\_rocm_sdk_devel'
if (-not (Test-Path $py))    { throw "No venv at $py. Run: uv run --no-project python scripts/windows/kyojin_win.py setup" }
if (-not (Test-Path $sdk))   { throw "No ROCm SDK at $sdk. Run: uv run --no-project python scripts/windows/kyojin_win.py setup" }
if (-not (Test-Path $Model)) { throw "Model directory not found: $Model" }
if (@(Get-ReleasedServer).Count) { throw "A server is already running. Stop it first: $PSCommandPath -Stop" }

# --- checks the released-backing launcher depends on ----------------------------------------------------------------
if (-not $Force) {
    $free = (Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB
    if ($free -lt 12.5) {
        throw ("Only {0:N1} GiB of commit is free, 12.5 is needed. Close Steam, browsers and other large programs (-Force to start anyway)." -f $free)
    }
    foreach ($setting in 'STANDBYIDLE', 'HIBERNATEIDLE') {
        # the last two hex values of the output are the AC and DC timeouts (0 = never)
        $values = @([regex]::Matches((powercfg /query SCHEME_CURRENT SUB_SLEEP $setting | Out-String), '0x[0-9a-fA-F]{8}') | ForEach-Object { $_.Value })
        if ($values.Count -ge 2 -and ($values[-2..-1] | Where-Object { [Convert]::ToUInt32($_, 16) -ne 0 })) {
            throw "Windows will sleep or hibernate on a timer ($setting). Set it to Never in Settings > System > Power (-Force to start anyway)."
        }
    }
}

# --- bearer token -------------------------------------------------------------------------------------------------
if (-not $Token) {
    if (-not (Test-Path $TokenFile)) {
        New-Item -ItemType Directory -Force -Path (Split-Path $TokenFile -Parent) | Out-Null
        $bytes = New-Object byte[] 4
        [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
        $new = 'qwen-flash-next-' + ([BitConverter]::ToString($bytes) -replace '-', '').ToLower()
        Set-Content -Path $TokenFile -Value $new -NoNewline -Encoding ascii
        icacls $TokenFile /inheritance:r /grant:r "$($env:USERNAME):(R,W)" | Out-Null   # readable by this user only
        Write-Host "Generated a new API token and saved it to $TokenFile" -ForegroundColor Yellow
    }
    $Token = (Get-Content -Raw $TokenFile).Trim()
}
if ($Token.Length -lt 8) { throw "The token is shorter than 8 characters." }
if ($Token -match '\s')  { throw "The token must not contain spaces." }

# --- optional firewall rule (needs an elevated shell; Private profile, local subnet only) ------------------------------
if ($OpenFirewall) {
    $name = "Kyojin Flash-Next server (TCP $Port)"
    Remove-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP -LocalPort $Port `
        -Action Allow -Profile Private -RemoteAddress LocalSubnet | Out-Null
    Write-Host "Firewall: inbound TCP $Port allowed on the Private profile from the local subnet." -ForegroundColor Green
}

# --- show how to connect ------------------------------------------------------------------------------------------
$ips = if ($HostAddress -eq '0.0.0.0') {
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and $_.PrefixOrigin -ne 'WellKnown' } |
        Select-Object -ExpandProperty IPAddress
} else { $HostAddress }
Write-Host ''
Write-Host "Kyojin Flash-Next server: $(Split-Path $Model -Leaf), context $Ctx, drafting $DraftPolicy, thinking default: $(if ($Thinking) {"on, effort $Effort"} else {'off'})"
foreach ($ip in $ips) { Write-Host "  Base URL : http://${ip}:$Port/v1" }
Write-Host "  API key  : $(if ($PSBoundParameters.ContainsKey('Token')) {'the -Token you passed'} else {$TokenFile})  (send as 'Authorization: Bearer <token>')"
Write-Host "  Model id : $ModelId"
Write-Host "  Stop     : $PSCommandPath -Stop"
Write-Host 'Ready when it prints "qserve: READY" (1-3 min). Keep sleep and hibernation off while it runs.'
Write-Host ''

# --- serve.py flags -------------------------------------------------------------------------------------------------
New-Item -ItemType Directory -Force -Path $SlotDir | Out-Null   # POST /slots/0?action=save does not create the directory
$serve = @(
    '--model', $Model,
    '--host', $HostAddress,
    '--port', "$Port",
    '--ctx', "$Ctx",
    '--cache-bits', "$CacheBits",
    '--draft-policy', $DraftPolicy,
    '--no-vision',
    '--model-id', $ModelId,
    '--slot-save-path', $SlotDir,
    '--default-max-tokens', "$MaxReply",
    '--default-reasoning-effort', $Effort
)
if (-not $Thinking) { $serve += '--no-thinking' }

# --- environment (restored when the server exits) -------------------------------------------------------------------
$set = @{
    PYTHONPATH        = $repo
    PYTHONUTF8        = '1'
    EXL3_ROCM_SDK     = $sdk
    EXL3_RC_GB        = $CheckpointGB.ToString([Globalization.CultureInfo]::InvariantCulture)   # "0.25" also on a comma-decimal locale
    KYOJIN_API_KEY    = $Token
    KYOJIN_SSE_PING_S = '15'
}
$saved = @{}
foreach ($k in $set.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $set[$k]) }

Push-Location $repo   # the launcher expects the repository root
try {
    # Windows PowerShell turns a program's stderr lines into errors when the output is redirected; with 'Stop' the first Python
    # warning would then kill the server.
    $ErrorActionPreference = 'Continue'
    & $py -X utf8 -u scripts\windows\probes\released_backing.py serve $Blocks -- @serve
    $code = $LASTEXITCODE
} finally {
    Pop-Location
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
}
exit $code
