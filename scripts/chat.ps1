param([ValidateRange(1, 65535)][int]$Port = 8080, [ValidateRange(1, 131072)][int]$MaxTokens = 768, [switch]$Thinking)
$ErrorActionPreference = 'Stop'
$messages = [System.Collections.Generic.List[object]]::new()
Write-Host 'Local model chat. Type /exit to quit; /clear starts a new conversation.'
while ($true) {
    $inputText = Read-Host 'You'
    if ($inputText -eq '/exit') { break }
    if ($inputText -eq '/clear') { $messages.Clear(); continue }
    if ([string]::IsNullOrWhiteSpace($inputText)) { continue }
    $messages.Add(@{ role = 'user'; content = $inputText })
    try {
        $body = @{ model = 'local'; messages = @($messages.ToArray()); stream = $true; max_tokens = $MaxTokens; chat_template_kwargs = @{ enable_thinking = [bool]$Thinking } } | ConvertTo-Json -Depth 8 -Compress
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
        $request = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port/v1/chat/completions")
        $request.Method = 'POST'
        $request.ContentType = 'application/json; charset=utf-8'
        $request.Accept = 'text/event-stream'
        $request.Timeout = [System.Threading.Timeout]::Infinite
        $request.ReadWriteTimeout = [System.Threading.Timeout]::Infinite
        $request.ContentLength = $bytes.Length
        $requestStream = $request.GetRequestStream()
        try { $requestStream.Write($bytes, 0, $bytes.Length) } finally { $requestStream.Dispose() }
        $response = $request.GetResponse()
        try {
            $reader = [System.IO.StreamReader]::new($response.GetResponseStream(), [System.Text.Encoding]::UTF8)
            try {
                $answer = [System.Text.StringBuilder]::new()
                $done = $false
                $answerStarted = $false
                $thinkingStarted = $false
                while ($null -ne ($line = $reader.ReadLine())) {
                    if (-not $line.StartsWith('data:')) { continue }
                    $data = $line.Substring(5).TrimStart()
                    if ($data -eq '[DONE]') { $done = $true; break }
                    if ([string]::IsNullOrWhiteSpace($data)) { continue }
                    $event = $data | ConvertFrom-Json
                    if ($event.error) { throw "Server error: $($event.error | ConvertTo-Json -Compress)" }
                    if (-not $event.choices -or $event.choices.Count -eq 0) { continue }
                    $delta = $event.choices[0].delta
                    if ($delta.reasoning_content) {
                        if (-not $thinkingStarted) { Write-Host 'Thinking: ' -NoNewline; $thinkingStarted = $true }
                        Write-Host $delta.reasoning_content -NoNewline
                    }
                    if ($delta.content) {
                        if (-not $answerStarted) {
                            if ($thinkingStarted) { Write-Host '' }
                            Write-Host 'Assistant: ' -NoNewline
                            $answerStarted = $true
                        }
                        Write-Host $delta.content -NoNewline
                        [void]$answer.Append([string]$delta.content)
                    }
                }
                if ($answerStarted -or $thinkingStarted) { Write-Host '' }
                if (-not $done) { throw 'The server stream ended before completion.' }
                if ($answer.Length -eq 0) { throw 'The server returned no visible assistant text.' }
                $messages.Add(@{ role = 'assistant'; content = $answer.ToString() })
            } finally { $reader.Dispose() }
        } finally { $response.Dispose() }
    } catch {
        $messages.RemoveAt($messages.Count - 1)
        Write-Warning "Request failed: $_"
    }
}
