param([switch]$Once)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName System.Windows.Forms
Add-Type -Name Browser -Namespace H100Score -MemberDefinition '[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$wslRepo = (wsl -d Ubuntu -- wslpath -a ($repo.Replace('\','/'))).Trim()
if ($LASTEXITCODE -ne 0 -or -not $wslRepo.StartsWith('/mnt/')) { throw 'WSL checkout unavailable' }
$runtime = '/home/atlanta/.local/share/Loop-Transformer/qwen17b_loop_shrink_16k/evalplus_runtime'
$folder = Join-Path $repo 'tmp/h100-tier1-scoring'
[void][IO.Directory]::CreateDirectory($folder)
$encoding = New-Object Text.UTF8Encoding($false)
$root = [Windows.Automation.AutomationElement]::RootElement
$children = [Windows.Automation.TreeScope]::Children
$desc = [Windows.Automation.TreeScope]::Descendants
$all = [Windows.Automation.Condition]::TrueCondition
$typed = New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::ControlTypeProperty, [Windows.Automation.ControlType]::Edit)
$file = 'H100_TIER1_EVALPLUS.json'

function Editor {
    foreach ($w in $root.FindAll($children,$all)) {
        if ($w.Current.ClassName -ne 'Chrome_WidgetWin_1' -or $w.Current.Name -notlike "$file - *code-server*") { continue }
        if ([H100Score.Browser]::GetForegroundWindow() -ne [IntPtr]$w.Current.NativeWindowHandle) { continue }
        $elements = $w.FindAll($desc,$typed)
        $url = $elements | Where-Object { $_.Current.Name -match 'Address and search bar|\u5730\u5740\u548c\u641c\u7d22\u680f' } | Select-Object -First 1
        if (-not $url) { continue }
        $address = $url.GetCurrentPattern([Windows.Automation.ValuePattern]::Pattern).Current.Value
        if ($address -notmatch 'vesta\.innerstar\.com/vesta/k8s/train-task-svc/2026101910420311242nda7lk1tkt8di/40000/v1/vscode') { continue }
        $expected = New-Object Windows.Automation.PropertyCondition([Windows.Automation.AutomationElement]::NameProperty,("/tmp/h100_g2_repro/"+$file))
        if (-not $w.FindFirst($desc,$expected)) { continue }
        $e = $elements | Where-Object { $_.Current.Name -in @($file, "$file, preview") } | Select-Object -First 1
        if ($e) { return @{editor=$e; window=[IntPtr]$w.Current.NativeWindowHandle} }
    }
}
function Keys($view,[string]$keys) {
    if ([H100Score.Browser]::GetForegroundWindow() -ne $view.window -or
        [Windows.Automation.AutomationElement]::FocusedElement.Current.Name -notin @($file, "$file, preview")) {
        throw 'Waiting for the H100 scoring editor'
    }
    [Windows.Forms.SendKeys]::SendWait($keys)
    Start-Sleep -Milliseconds 250
}
function Transfer($view, [string]$reply) {
    $view.editor.SetFocus()
    $previous = [Windows.Forms.Clipboard]::GetDataObject()
    try {
        Keys $view '^a'
        Keys $view '^c'
        $raw = [Windows.Forms.Clipboard]::GetText()
        $request = $raw | ConvertFrom-Json
        if (-not $reply) { return $raw }
        $answer = $reply | ConvertFrom-Json
        $ping = $request.action -eq 'PING' -and $answer.action -eq 'PONG' -and $answer.probe -eq $request.probe
        $score = $request.action -eq 'SCORE' -and $answer.action -eq 'SCORED' -and $request.arm -eq 'G2_repro' -and $answer.arm -eq $request.arm -and $answer.step -eq $request.step
        if (-not ($ping -or $score)) { throw 'The active H100 request has changed' }
        [Windows.Forms.Clipboard]::SetText($reply)
        Keys $view '^v'
        Keys $view '^s'
    } finally {
        if ($previous) { [Windows.Forms.Clipboard]::SetDataObject($previous,$true) }
    }
}
$lock = [IO.File]::Open((Join-Path $folder 'relay.lock'),'OpenOrCreate','ReadWrite','None')
try {
    do {
        try {
            $view = Editor
            if ($view) {
                $head = $view.editor.GetCurrentPattern([Windows.Automation.TextPattern]::Pattern).DocumentRange.GetText(500)
                if ($head -match '"action"\s*:\s*"(PING|SCORE|COMPLETE)"') {
                    $raw = Transfer $view ''
                    $r = $raw | ConvertFrom-Json
                    if ($r.action -eq 'COMPLETE' -and $r.arm -eq 'G2_repro') { break }
                    if ($r.action -eq 'PING') {
                        Transfer $view (@{action='PONG'; probe=$r.probe} | ConvertTo-Json -Compress)
                        Write-Output ("{0:o} H100 round trip {1}" -f (Get-Date),$r.probe)
                    } elseif ($r.action -eq 'SCORE' -and $r.arm -eq 'G2_repro' -and $r.step -in @(4000,8000,12000)) {
                        $stem = "tmp/h100-tier1-scoring/G2_repro-"+$r.step
                        $answer = Join-Path $repo ($stem+'.reply.json')
                        [IO.File]::WriteAllText((Join-Path $repo ($stem+'.request.json')),$raw,$encoding)
                        wsl -d Ubuntu --cd $wslRepo -- python3 -B -m runs.qwen17b_loop_shrink_16k.score_g2_repro_h100 score ($stem+'.request.json') ($stem+'.reply.json') --runtime $runtime
                        if ($LASTEXITCODE -ne 0) { throw 'WSL official scoring failed' }
                        $view = Editor
                        if ($view) { Transfer $view ([IO.File]::ReadAllText($answer,$encoding)) }
                    }
                }
            }
        } catch { Write-Output ("{0:o} {1}" -f (Get-Date),$_.Exception.Message) }
        if (-not $Once) { Start-Sleep -Seconds 30 }
    } while (-not $Once)
} finally { $lock.Dispose() }
