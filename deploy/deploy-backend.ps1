<#
.SYNOPSIS
  Build the backend image with Cloud Build and deploy it to Cloud Run.

.DESCRIPTION
  1. Uploads backend/ (minus .gcloudignore entries) and builds the Dockerfile
     with Cloud Build -- no local Docker needed.
  2. Fills in deploy/cloudrun-service.yaml and applies it.
  3. Allows public (unauthenticated) access, because the browser frontend
     calls the API directly. The API has no login yet, see deploy/README.md.

.EXAMPLE
  .\deploy\deploy-backend.ps1 -ProjectId my-project -FrontendUrl "https://my-app.vercel.app"
#>
param(
    [Parameter(Mandatory = $true)][string]$ProjectId,
    [string]$Region = "europe-west3",
    [string]$Service = "attendance-api",
    [string]$Repository = "attendance",
    [string]$ServiceAccountName = "attendance-api",
    # Extra allowed CORS origins, comma-separated (the deployed frontend URL).
    [string]$FrontendUrl = "",
    [string]$EnvFile = (Join-Path $PSScriptRoot "..\backend\.env")
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")

function Invoke-Gcloud {
    & gcloud @args
    if ($LASTEXITCODE -ne 0) { throw "gcloud $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

function Read-DotEnvValue([string]$Path, [string]$Name) {
    if (-not (Test-Path -LiteralPath $Path)) { return "" }
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        if ($line -match "^\s*$Name\s*=\s*(.*)\s*$") { return $Matches[1].Trim().Trim('"').Trim("'") }
    }
    return ""
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "gcloud is not installed. Install the Google Cloud CLI: https://cloud.google.com/sdk/docs/install"
}

# Tag images with the commit so every deploy is traceable and can be rolled back.
$commit = (& git -C $repoRoot rev-parse --short HEAD).Trim()
$dirty = (& git -C $repoRoot status --porcelain -- backend)
if ($dirty) {
    Write-Warning "backend/ has uncommitted changes; they WILL be included in this build."
    $commit = "$commit-dirty-$(Get-Date -Format yyyyMMddHHmmss)"
}
$image = "$Region-docker.pkg.dev/$ProjectId/$Repository/${Service}:$commit"

Write-Host "== Building $image with Cloud Build (first build: ~15-25 min)"
# e2-highcpu-8 makes the large pip install noticeably faster than the default machine.
Invoke-Gcloud builds submit (Join-Path $repoRoot "backend") --project $ProjectId --tag $image --timeout 3600s --machine-type e2-highcpu-8

$supabaseUrl = Read-DotEnvValue $EnvFile "SUPABASE_URL"
if (-not $supabaseUrl) { Write-Warning "SUPABASE_URL not found in $EnvFile; visitor photos will be disabled." }

$serviceYaml = (Get-Content -LiteralPath (Join-Path $PSScriptRoot "cloudrun-service.yaml") -Raw -Encoding UTF8)
$serviceYaml = $serviceYaml.Replace("__SERVICE__", $Service).Replace("__REGION__", $Region).Replace("__IMAGE__", $image)
$serviceYaml = $serviceYaml.Replace("__SERVICE_ACCOUNT__", "$ServiceAccountName@$ProjectId.iam.gserviceaccount.com")
$serviceYaml = $serviceYaml.Replace("__FRONTEND_URL__", $FrontendUrl).Replace("__SUPABASE_URL__", $supabaseUrl)

$renderedFile = Join-Path ([System.IO.Path]::GetTempPath()) "attendance-cloudrun-service.yaml"
[System.IO.File]::WriteAllText($renderedFile, $serviceYaml, (New-Object System.Text.UTF8Encoding($false)))
try {
    Write-Host "== Deploying Cloud Run service '$Service'"
    Invoke-Gcloud run services replace $renderedFile --project $ProjectId --region $Region
} finally {
    Remove-Item -LiteralPath $renderedFile -Force
}

Write-Host "== Allowing public access (the browser frontend calls the API directly)"
Invoke-Gcloud run services add-iam-policy-binding $Service --project $ProjectId --region $Region --member allUsers --role roles/run.invoker | Out-Null

$url = (& gcloud run services describe $Service --project $ProjectId --region $Region --format "value(status.url)").Trim()
Write-Host ""
Write-Host "Deployed: $url"
Write-Host "Health:   $url/api/health"
Write-Host "Frontend: set VITE_API_URL=$url/api and rebuild/redeploy the frontend."
