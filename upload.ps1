
$ErrorActionPreference = "Stop"

$src = "C:\Users\krish\OneDrive\Desktop\jarvis"
$dst = "$src\JARVIS-AI"

if (!(Test-Path "$dst\.git")) { throw "Git repository missing" }

robocopy $src $dst /E /R:2 /W:2 /XD .git JARVIS-AI node_modules .venv venv __pycache__ /XF .env .env.local .env.production *.log

if ($LASTEXITCODE -ge 8) { throw "Copy failed" }

Add-Content "$dst\.gitignore" "`n.env`n.env.*`n!.env.example"

git -C $dst add -A

if (git -C $dst status --porcelain) {
    git -C $dst commit -m "Migrate complete JARVIS project"
}

git -C $dst push origin main

Write-Host "UPLOAD SUCCESSFUL" -ForegroundColor Green
