# Offline Windows entry point for the unpacked Linux kit.
# Example: .\triton-guard.ps1 -Distribution Ubuntu -Install
param(
    [string]$Distribution,
    [string]$LinuxUser,
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9._-]*$')]
    [string]$Instance,
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
if (-not $PSBoundParameters.ContainsKey('Instance')) {
    $Instance = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'VERSION') -Raw).Trim()
    if ($Instance -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(\.dev[0-9]+)?$') { throw 'Invalid kit version.' }
}
$cli = @($args)
$wsl = Join-Path $env:WINDIR 'System32\wsl.exe'
if (!(Test-Path -LiteralPath $wsl -PathType Leaf)) { throw 'Use 64-bit PowerShell with WSL2 installed.' }
if (-not $Distribution -or $Distribution.StartsWith('-')) {
    throw 'Specify a WSL2 distribution with -Distribution, e.g. Ubuntu.'
}
$selectDistro = @('--distribution', $Distribution)
if ($LinuxUser) {
    if ($LinuxUser.StartsWith('-')) { throw 'Invalid Linux user.' }
    $selectDistro += @('--user', $LinuxUser)
}
if ($Install -and $cli.Count) { throw 'Run -Install separately from verification commands.' }
$action = if ($Install) { 'install' } else { 'run' }
$oldEncoding = $env:WSL_UTF8
try {
    $env:WSL_UTF8 = '1'
    & $wsl @selectDistro --cd $PSScriptRoot --exec /bin/bash ./wsl.sh $action $Instance $PWD.ProviderPath @cli
    $result = $LASTEXITCODE
} finally {
    $env:WSL_UTF8 = $oldEncoding
}
exit $result
