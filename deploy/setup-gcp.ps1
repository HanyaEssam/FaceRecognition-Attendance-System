<#
.SYNOPSIS
  One-time Google Cloud setup for the attendance backend.

.DESCRIPTION
  Enables the required APIs, creates the Artifact Registry repository and a
  dedicated service account, and stores DATABASE_URL and
  SUPABASE_SERVICE_ROLE_KEY in Secret Manager (read from backend/.env).
  Safe to re-run: existing resources are kept, secrets get a new version.

.EXAMPLE
  .\deploy\setup-gcp.ps1 -ProjectId my-project
#>
param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    # Frankfurt: same area as the Supabase database (eu-central-1).
    [string]$Region = "europe-west3",
    [string]$Repository = "attendance",
    [string]$ServiceAccountName = "attendance-api",
    [string]$EnvFile = (Join-Path $PSScriptRoot "..\backend\.env")
)

$ErrorActionPreference = "Stop"

function Invoke-Gcloud {
    # Run gcloud and stop on failure (PowerShell 5.1 does not do this for native commands).
    & gcloud @args
    if ($LASTEXITCODE -ne 0) { throw "gcloud $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

function Test-Gcloud {
    # True when the gcloud command succeeds; used for "does it exist?" checks.
    & gcloud @args 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Read-DotEnv([string]$Path) {
    $values = @{}
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $values[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
        }
    }
    return $values
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "gcloud is not installed. Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install"
}
if (-not (Test-Path -LiteralPath $EnvFile)) { throw "Env file not found: $EnvFile" }

Write-Host "== Project $ProjectId, region $Region"
Invoke-Gcloud config set project $ProjectId

Write-Host "== Enabling APIs (first time can take a minute)"
Invoke-Gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com

Write-Host "== Artifact Registry repository '$Repository'"
if (-not (Test-Gcloud artifacts repositories describe $Repository --location $Region)) {
    Invoke-Gcloud artifacts repositories create $Repository --repository-format docker --location $Region --description "Attendance system images"
}

$serviceAccount = "$ServiceAccountName@$ProjectId.iam.gserviceaccount.com"
Write-Host "== Service account $serviceAccount"
if (-not (Test-Gcloud iam service-accounts describe $serviceAccount)) {
    Invoke-Gcloud iam service-accounts create $ServiceAccountName --display-name "Attendance API (Cloud Run)"
}

Write-Host "== Secrets (values read from $EnvFile; never printed)"
$envValues = Read-DotEnv $EnvFile
$secrets = [ordered]@{
    "attendance-database-url"              = "DATABASE_URL"
    "attendance-supabase-service-role-key" = "SUPABASE_SERVICE_ROLE_KEY"
}
foreach ($secretName in $secrets.Keys) {
    $variable = $secrets[$secretName]
    $value = $envValues[$variable]
    if (-not $value) { throw "$variable is missing or empty in $EnvFile" }

    # Write without a trailing newline so the secret is exactly the value.
    $tempFile = [System.IO.Path]::GetTempFileName()
    try {
        [System.IO.File]::WriteAllText($tempFile, $value, (New-Object System.Text.UTF8Encoding($false)))
        if (Test-Gcloud secrets describe $secretName) {
            Invoke-Gcloud secrets versions add $secretName --data-file $tempFile
        } else {
            Invoke-Gcloud secrets create $secretName --replication-policy automatic --data-file $tempFile
        }
    } finally {
        Remove-Item -LiteralPath $tempFile -Force
    }

    Invoke-Gcloud secrets add-iam-policy-binding $secretName --member "serviceAccount:$serviceAccount" --role roles/secretmanager.secretAccessor | Out-Null
    Write-Host "   $secretName <- $variable"
}

Write-Host ""
Write-Host "Setup complete. Next: .\deploy\deploy-backend.ps1 -ProjectId $ProjectId -Region $Region"
