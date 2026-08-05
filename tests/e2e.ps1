# Compose end-to-end suite (PowerShell).
# Requires: Docker Compose, curl.exe, Python 3
# Usage (from repo root):
#   pwsh -File tests/e2e.ps1
#   powershell -ExecutionPolicy Bypass -File tests/e2e.ps1

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$DevNull = if ($env:OS -like "*Windows*") { "NUL" } else { "/dev/null" }

function Get-Python {
    foreach ($name in @("python3", "python", "py")) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { continue }
        if ($name -eq "py") {
            return @{ File = $cmd.Source; PrefixArgs = @("-3") }
        }
        return @{ File = $cmd.Source; PrefixArgs = @() }
    }
    throw "python3, python, or py is required"
}

function Invoke-Python {
    param(
        [Parameter(Mandatory = $true)][string[]]$PythonArgs,
        [string]$StdinText = $null
    )
    $py = Get-Python
    $allArgs = @()
    $allArgs += $py.PrefixArgs
    $allArgs += $PythonArgs
    if ($null -ne $StdinText) {
        $StdinText | & $py.File @allArgs
    } else {
        & $py.File @allArgs
    }
    if ($LASTEXITCODE -ne 0) {
        throw "python exited with code $LASTEXITCODE ($($PythonArgs -join ' '))"
    }
}

function Get-HttpCode {
    param([Parameter(Mandatory = $true)][string[]]$CurlArgs)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & curl.exe @CurlArgs 2>$null
        if ($null -eq $output) { return "" }
        return ([string]$output).Trim()
    } finally {
        $ErrorActionPreference = $prev
    }
}

$project = "piisser-e2e-{0}-{1}" -f $PID, [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()

function Invoke-Compose {
    param([Parameter(Mandatory = $true)][string[]]$ComposeArgs)
    & docker compose -p $project @ComposeArgs
    if ($LASTEXITCODE -ne 0) {
        throw "docker compose failed: $($ComposeArgs -join ' ')"
    }
}

$script:cleaned = $false
function Invoke-Cleanup {
    if ($script:cleaned) { return }
    $script:cleaned = $true
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & docker compose -p $project down --volumes --remove-orphans 1>$null 2>$null
    } finally {
        $ErrorActionPreference = $prev
    }
}

$tmpInput = Join-Path ([System.IO.Path]::GetTempPath()) ("piisser-e2e-input-{0}.txt" -f $PID)
$tmpEmpty = Join-Path ([System.IO.Path]::GetTempPath()) ("piisser-e2e-empty-{0}.txt" -f $PID)
$tmpOversize = Join-Path ([System.IO.Path]::GetTempPath()) ("piisser-e2e-oversize-{0}.txt" -f $PID)
$tmpNonAscii = Join-Path ([System.IO.Path]::GetTempPath()) ("piisser-e2e-nonascii-{0}.bin" -f $PID)

try {
    Write-Host "e2e project=$project"
    Invoke-Compose @("up", "-d", "--build")

    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        $code = Get-HttpCode @(
            "--silent", "--output", $DevNull, "--write-out", "%{http_code}",
            "http://127.0.0.1:8080/health/ready"
        )
        if ($code -eq "200") {
            $ready = $true
            break
        }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) {
        Write-Host "ready probe failed within 90s" -ForegroundColor Red
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try { & docker compose -p $project logs } catch { }
        $ErrorActionPreference = $prev
        exit 1
    }

    $Person = "Ada Lovelace"
    $Address = "4 Northstar Lane"
    $Email = "ada@example.com"
    $Phone = "+1-415-555-2671"
    $Ip = "192.0.2.10"
    $Card = "4111 1111 1111 1111"
    $Secret = "AKIAIOSFODNN7EXAMPLE"
    $Profanity = "d*amn"
    $Marker = "E2E_PRIVATE_MARKER_7c4e91ab"

    $requestText = "Person gamma record: $Person. Address gamma record: $Address. gamma filed. Email $Email phone $Phone host $Ip card $Card key $Secret note $Profanity marker $Marker."

    [System.IO.File]::WriteAllText($tmpInput, $requestText, [System.Text.Encoding]::ASCII)
    [System.IO.File]::WriteAllBytes($tmpEmpty, [byte[]]@())

    $response = & curl.exe --silent --show-error --fail-with-body `
        --form "input=<$tmpInput" `
        "http://127.0.0.1:8080/api/v1/find/ascii"
    if ($LASTEXITCODE -ne 0) {
        throw "ascii find request failed"
    }

    Invoke-Python -PythonArgs @(
        "tests/e2e_assert_ascii.py",
        $requestText, $Person, $Address, $Email, $Phone, $Ip, $Card, $Secret, $Profanity, $Marker
    ) -StdinText $response

    $emptyCode = Get-HttpCode @(
        "--silent", "--output", $DevNull, "--write-out", "%{http_code}",
        "--form", "input=<$tmpEmpty",
        "http://127.0.0.1:8080/api/v1/find/ascii"
    )
    if ($emptyCode -ne "400") {
        throw "empty expected 400 got $emptyCode"
    }

    $oversizeBytes = New-Object byte[] 1048577
    for ($i = 0; $i -lt $oversizeBytes.Length; $i++) { $oversizeBytes[$i] = [byte][char]"a" }
    [System.IO.File]::WriteAllBytes($tmpOversize, $oversizeBytes)
    $oversizedCode = Get-HttpCode @(
        "--silent", "--output", $DevNull, "--write-out", "%{http_code}",
        "--form", "input=<$tmpOversize",
        "http://127.0.0.1:8080/api/v1/find/ascii"
    )
    if ($oversizedCode -ne "413") {
        throw "oversized expected 413 got $oversizedCode"
    }

    [System.IO.File]::WriteAllBytes($tmpNonAscii, [byte[]](0x63, 0x61, 0x66, 0xc3, 0xa9))
    $nonAsciiCode = Get-HttpCode @(
        "--silent", "--output", $DevNull, "--write-out", "%{http_code}",
        "--form", "input=<$tmpNonAscii",
        "http://127.0.0.1:8080/api/v1/find/ascii"
    )
    if ($nonAsciiCode -ne "422") {
        throw "non-ascii expected 422 got $nonAsciiCode"
    }

    $malformedCode = Get-HttpCode @(
        "--silent", "--output", $DevNull, "--write-out", "%{http_code}",
        "-H", "Content-Type: multipart/form-data; boundary=bad",
        "--data", "not-multipart",
        "http://127.0.0.1:8080/api/v1/find/ascii"
    )
    if ($malformedCode -ne "400") {
        throw "malformed expected 400 got $malformedCode"
    }

    $apiCid = (& docker compose -p $project ps -q api | Out-String).Trim()
    $mlCid = (& docker compose -p $project ps -q ml | Out-String).Trim()
    if (-not $apiCid -or -not $mlCid) {
        throw "missing container ids"
    }

    $apiLogs = & docker logs $apiCid 2>&1 | Out-String
    $mlLogs = & docker logs $mlCid 2>&1 | Out-String
    $logs = $apiLogs + $mlLogs

    Invoke-Python -PythonArgs @(
        "tests/e2e_assert_no_log_leak.py", "values",
        $Person, $Address, $Email, $Phone, $Ip, $Card, $Secret, $Profanity, $Marker
    ) -StdinText $logs
    Invoke-Python -PythonArgs @(
        "tests/e2e_assert_no_log_leak.py", "digests", $response
    ) -StdinText $logs

    Invoke-Python -PythonArgs @("tests/e2e_assert_hardening.py", $apiCid, "api")
    Invoke-Python -PythonArgs @("tests/e2e_assert_hardening.py", $mlCid, "ml")

    $mlReachable = $false
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & curl.exe --silent --connect-timeout 1 --max-time 2 `
            --output $DevNull --write-out "" `
            "http://127.0.0.1:8091/health/live" 1>$null 2>$null
        if ($LASTEXITCODE -eq 0) { $mlReachable = $true }
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($mlReachable) {
        throw "ML port 8091 is reachable on host"
    }

    Write-Host "e2e passed"
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $tmpInput, $tmpEmpty, $tmpOversize, $tmpNonAscii
    Invoke-Cleanup
}
