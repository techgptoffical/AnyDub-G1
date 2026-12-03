param(
    [Parameter(Mandatory)][string]$Output,
    [ValidateSet("clean","effects","rapid","overlap","suite")][string]$Fixture = "clean",
    [string]$Recording,
    [string]$Reference,
    [string]$Model,
    [ValidateSet(512,1024)][int]$Capacity = 1024,
    [ValidateSet("fp16","bf16","fp32")][string]$DepthDtype,
    [ValidateSet(32,64,128)][int]$InlineRows,
    [ValidateSet("webrtc","silero")][string]$Vad = "webrtc",
    [ValidateSet("greedy_search","modified_beam_search")][string]$AsrDecoder = "greedy_search",
    [ValidateSet("full","voiced")][string]$SpeakerEvidence = "full",
    [switch]$WholeLineVoice,
    [switch]$SerialGpuLoad,
    [ValidateSet("off","early","shadow")][string]$Speculation = "early",
    [ValidateSet("off","parakeet-fp32","parakeet-fp16")][string]$AsrRefine = "off",
    [ValidateSet("device","clock")][string]$Sink = "device",
    [ValidateRange(1,10000)][int]$Repeat = 1
)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$out = [IO.Path]::GetFullPath($Output)
$traceParent = Split-Path -Parent $out
if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath "$out-vram.csv")) {
    throw "Choose a fresh evidence directory."
}
New-Item -ItemType Directory -Path $traceParent -Force | Out-Null
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$state = Join-Path $PSScriptRoot "runs\$([guid]::NewGuid())"
$root = Join-Path $PSScriptRoot "fixtures"
if ($Recording) {
    if ($PSBoundParameters.ContainsKey("Fixture")) { throw "Choose either -Recording or -Fixture." }
    $wav = (Resolve-Path -LiteralPath $Recording).Path
    $referencePath = if ($Reference) { (Resolve-Path -LiteralPath $Reference).Path } else {
        [IO.Path]::ChangeExtension($wav, ".reference.json")
    }
    & $python (Join-Path $PSScriptRoot "benchmark.py") check-reference $wav --reference $referencePath
    if ($LASTEXITCODE -ne 0) { throw "Gameplay recording or annotation validation failed." }
    $game = "replay-recording"
} elseif ($Reference) {
    throw "-Reference requires -Recording."
} elseif ($Fixture -eq "suite") {
    $suiteRoot = Join-Path $state "fixture"
    & $python (Join-Path $PSScriptRoot "benchmark.py") suite $root $suiteRoot
    if ($LASTEXITCODE -ne 0) { throw "Replay suite generation failed." }
    $root = $suiteRoot
} elseif ($Fixture -eq "overlap") {
    $overlapRoot = Join-Path $state "fixture"
    & $python (Join-Path $PSScriptRoot "benchmark.py") fixture (Join-Path $root "studio") overlap --output-dir $overlapRoot
    if ($LASTEXITCODE -ne 0) { throw "Overlap fixture generation failed." }
    $root = $overlapRoot
}
if (!$Recording) {
    $wav = Join-Path $root "$Fixture.wav"
    $referencePath = Join-Path $root "$Fixture.json"
    $game = "replay-$Fixture"
}
$args = @((Join-Path $PSScriptRoot "engine.py"),"--wav",$wav,"--game",$game,
    "--mode","gpu","--sink",$Sink,"--state",$state,"--output",$out,
    "--maya-capacity","$Capacity","--repeat","$Repeat","--vad",$Vad,
    "--asr-decoder",$AsrDecoder,"--speaker-evidence",$SpeakerEvidence,"--no-cache")
if ($Repeat -eq 1) { $args += "--save-audio" }
if ($Model) { $args += @("--mt-model",$Model) }
if ($DepthDtype) { $args += @("--maya-depth-dtype",$DepthDtype) }
if ($InlineRows) { $args += @("--maya-inline-rows","$InlineRows") }
if ($SerialGpuLoad) { $args += "--serial-gpu-load" }
if ($WholeLineVoice) { $args += "--whole-line-voice" }
$args += @("--speculation",$Speculation)
$args += @("--asr-refine",$AsrRefine)
$sampler = Start-Process -FilePath (Get-Command nvidia-smi).Source -ArgumentList @(
    "--query-gpu=timestamp,memory.used,memory.free,utilization.gpu","--format=csv","-l","3"
) -RedirectStandardOutput "$out-vram.csv" -RedirectStandardError "$out-vram-error.log" -PassThru -WindowStyle Hidden
try {
    & $python -u @args
    $engineExit = $LASTEXITCODE
} finally {
    if (!$sampler.HasExited) { Stop-Process -Id $sampler.Id }
}
if (Test-Path -LiteralPath "$out\trace.jsonl") {
    & $python (Join-Path $PSScriptRoot "benchmark.py") report $out --reference $referencePath
    if ($LASTEXITCODE -ne 0) { throw "Replay report failed." }
}
if ($engineExit -ne 0) { throw "Replay engine failed, exit code $engineExit." }
