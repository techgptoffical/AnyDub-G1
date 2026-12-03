param([string]$Output = "$PSScriptRoot\fixtures\studio")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$lines = @(
    @("Male", "Wait for me by the bridge."),
    @("Female", "There are three people in the car."),
    @("Male", "I left the keys on the table."),
    @("Female", "Keep your voice down. They can hear us."),
    @("Male", "Open the door when I give you the signal."),
    @("Female", "We have to leave before the sun comes up.")
)
$labels = @()
try {
    for ($i=0; $i -lt $lines.Count; $i++) {
        $gender = [System.Enum]::Parse([System.Speech.Synthesis.VoiceGender], $lines[$i][0])
        $voice = $synth.GetInstalledVoices() | Where-Object {
            $_.Enabled -and $_.VoiceInfo.Gender -eq $gender -and $_.VoiceInfo.Culture.Name -like "en-*"
        } | Select-Object -First 1
        if (!$voice) { throw "Missing English $gender Windows fixture voice" }
        $synth.SelectVoice($voice.VoiceInfo.Name)
        $file = "line-$($i+1).wav"
        $synth.SetOutputToWaveFile((Join-Path $Output $file), $format)
        $synth.Speak($lines[$i][1])
        $synth.SetOutputToNull()
        $labels += [pscustomobject]@{file=$file; speaker=$voice.VoiceInfo.Name; text=$lines[$i][1]; origin="Windows synthetic English test speech"}
    }
    $labels | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath (Join-Path $Output "labels.json")
} finally { $synth.Dispose() }

