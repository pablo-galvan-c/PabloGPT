# Build script for PabloGPT
# Builds the executable and copies necessary data files
# Temporarily embeds the AWS Bedrock token during build

Write-Host "Building PabloGPT executable..." -ForegroundColor Green

# Clean any cached Python files that might interfere
Write-Host "Cleaning Python cache..." -ForegroundColor Green
Get-ChildItem -Path src -Recurse -Name "__pycache__" -ErrorAction SilentlyContinue | ForEach-Object {
    Remove-Item -Path "src\$_" -Recurse -Force -ErrorAction SilentlyContinue
}

# Read the token from environment or token.txt
$token = $env:AWS_BEARER_TOKEN_BEDROCK
if (-not $token) {
    if (Test-Path "token.txt") {
        $tokenContent = Get-Content "token.txt" -Raw
        if ($tokenContent -match 'AWS_BEARER_TOKEN_BEDROCK=(.+)') {
            $token = $matches[1].Trim()
        }
    }
}

if (-not $token) {
    Write-Host "Error: AWS_BEARER_TOKEN_BEDROCK not found in environment or token.txt" -ForegroundColor Red
    exit 1
}

Write-Host "Using AWS Bedrock token (first 132 chars): $($token.Substring(0, 132))..." -ForegroundColor Yellow

# Backup the original credentials file
$credentialsFile = "src/core/credentials.py"
$backupFile = "$credentialsFile.backup"
Copy-Item $credentialsFile $backupFile -Force

try {
    # Replace placeholder with real token
    Write-Host "Embedding token in credentials..." -ForegroundColor Green
    $content = Get-Content $credentialsFile -Raw
    # Escape the regex pattern properly
    $pattern = [regex]::Escape("{{AWS_BEDROCK_TOKEN_PLACEHOLDER}}")
    
    $content = $content -replace $pattern, $token
    
    # Ensure file ends with newline
    if (-not $content.EndsWith("`n")) {
        $content += "`n"
    }
    
    # Write with proper encoding
    [System.IO.File]::WriteAllText($credentialsFile, $content, [System.Text.Encoding]::UTF8)
    Write-Host "Token embedded successfully (first 50 chars): $($token.Substring(0, 50))..." -ForegroundColor Green
    
    # Clean build directories to force fresh compilation
    Write-Host "Cleaning old build files..." -ForegroundColor Green
    if (Test-Path "build") { Remove-Item -Path "build" -Recurse -Force }
    if (Test-Path "dist") { Remove-Item -Path "dist" -Recurse -Force }
    
    # Run PyInstaller
    Write-Host "Running PyInstaller..." -ForegroundColor Green
    pyinstaller PabloGPT.spec -y
    
    # Copy dbs folder to the bundle
    $source_dbs = "dbs"
    $dest_dbs = "dist/PabloGPT/dbs"
    
    if (Test-Path $source_dbs) {
        Write-Host "Copying dbs folder to bundle..." -ForegroundColor Green
        Copy-Item -Path $source_dbs -Destination $dest_dbs -Recurse -Force
        Write-Host "Copied dbs folder" -ForegroundColor Green
    } else {
        Write-Host "Warning: dbs folder not found!" -ForegroundColor Yellow
    }
    
    Write-Host "Build complete! Run: ./dist/PabloGPT/PabloGPT.exe" -ForegroundColor Green
}
finally {
    # Restore the original credentials file (remove token)
    Write-Host "Restoring placeholder in credentials..." -ForegroundColor Green
    if (Test-Path $backupFile) {
        Copy-Item $backupFile $credentialsFile -Force
        Remove-Item $backupFile -Force
        Write-Host "Placeholder restored." -ForegroundColor Green
    } else {
        Write-Host "Warning: Backup file not found, skipping restoration." -ForegroundColor Yellow
    }
}
