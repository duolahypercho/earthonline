param(
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [string]$Server = 'llama-server.exe',
    [ValidateRange(1, 65535)]
    [int]$Port = 8088,
    [ValidateRange(1, 64)]
    [int]$Threads = 4,
    [ValidateRange(0, 100)]
    [int]$Poll = 50,
    [ValidateRange(512, 32768)]
    [int]$Context = 8192,
    [ValidateRange(1, 4)]
    [int]$Parallel = 4
)

$ErrorActionPreference = 'Stop'
$binary = (Get-Command -Name $Server -CommandType Application).Source
$modelFile = Get-Item -LiteralPath $Model
if ($modelFile.PSIsContainer) {
    throw "Expected a local GGUF file: $Model"
}
$stream = [System.IO.File]::OpenRead($modelFile.FullName)
try {
    $header = New-Object byte[] 4
    if ($stream.Read($header, 0, $header.Length) -ne $header.Length -or
        [System.Text.Encoding]::ASCII.GetString($header) -ne 'GGUF') {
        throw "Invalid GGUF header: $($modelFile.FullName)"
    }
} finally {
    $stream.Dispose()
}

Write-Host "Earth Online NPC LLM: http://127.0.0.1:$Port/v1/chat/completions"
$serverArgs = @(
    '-m', $modelFile.FullName, '--alias', 'local', '-ngl', '0', '--device', 'none',
    '-t', $Threads, '-c', $Context, '-np', $Parallel, '--poll', $Poll,
    '--reasoning', 'off', '--reasoning-budget', '0', '--host', '127.0.0.1', '--port', $Port
)
& $binary @serverArgs
if ($LASTEXITCODE -ne 0) {
    throw "llama-server exited with code $LASTEXITCODE"
}
