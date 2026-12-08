$ErrorActionPreference = 'Stop'

$backend = Join-Path $PSScriptRoot 'backend'
$activate = Join-Path $backend '.venv\Scripts\Activate.ps1'

if (-not (Test-Path $activate)) {
    throw "Backend virtual environment not found. Create it with: python -m venv `"$backend\.venv`""
}

$python = Join-Path $backend '.venv\Scripts\python.exe'

$backendProcess = Start-Process -FilePath $python `
    -ArgumentList @('server.py') `
    -WorkingDirectory $backend -PassThru

Write-Host "TangiCare started (PID $($backendProcess.Id)): http://localhost:8000/"
$lanAddresses = Get-NetIPConfiguration |
    Where-Object { $_.NetAdapter.Status -eq 'Up' -and $_.IPv4DefaultGateway } |
    ForEach-Object { $_.IPv4Address } |
    Where-Object { $_.IPAddress -notlike '169.254*' } |
    Select-Object -ExpandProperty IPAddress -Unique
foreach ($address in $lanAddresses) {
    Write-Host "For laptops on the same network: http://${address}:8000/"
}
