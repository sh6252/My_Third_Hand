# Start the database, the API server and the chat page.
# Usage, from any folder: .\start.ps1
# To stop: Ctrl+C in each of the two windows that open.

$root = $PSScriptRoot
$api = 'http://127.0.0.1:8000/version'
$page = 'http://127.0.0.1:8501'

function Test-Port($port) {
    [bool](Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
}

function Wait-Address($address) {
    foreach ($i in 1..60) {
        try {
            $null = Invoke-WebRequest $address -UseBasicParsing -TimeoutSec 5
            return $true
        } catch { Start-Sleep -Seconds 1 }
    }
    return $false
}

function Open-Window($title, $command) {
    # -NoExit keeps the window open, so an error can be read.
    Start-Process powershell -WorkingDirectory $root -ArgumentList @(
        '-NoExit', '-Command', "`$Host.UI.RawUI.WindowTitle = '$title'; $command")
}

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Docker לא פועל. כדאי לפתוח את Docker Desktop, לחכות שיסיים לעלות ולנסות שוב.'
    exit 1
}

Write-Host 'מפעיל את מסד הנתונים...'
docker compose --project-directory $root up -d --wait
if ($LASTEXITCODE -ne 0) {
    Write-Host 'מסד הנתונים לא עלה. הסיבה כתובה למעלה.'
    exit 1
}

if (Test-Port 8000) {
    Write-Host 'פורט 8000 כבר בשימוש, כנראה השרת כבר פועל. לא הפעלתי אותו שוב.'
} else {
    Write-Host 'מפעיל את השרת...'
    Open-Window 'Server' 'python -m uvicorn main:app --app-dir app'
    if (-not (Wait-Address $api)) {
        Write-Host 'השרת לא עלה. הסיבה כתובה בחלון שלו.'
        exit 1
    }
}

if (Test-Port 8501) {
    Write-Host "פורט 8501 כבר בשימוש, כנראה הדף כבר פועל. לא הפעלתי אותו שוב."
} else {
    Write-Host 'מפעיל את הדף...'
    # A fixed port: otherwise Streamlit moves to another one without a warning.
    Open-Window 'Page' 'python -m streamlit run app/page.py --server.port 8501'
    if (-not (Wait-Address $page)) {
        Write-Host 'הדף לא עלה. הסיבה כתובה בחלון שלו.'
        exit 1
    }
}

Write-Host "הכול פועל. הדף: $page"
