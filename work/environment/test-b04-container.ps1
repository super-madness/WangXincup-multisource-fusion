param(
    [ValidateSet('V2','P1AValidation','P1ATest')][string]$Dataset = 'V2',
    [ValidateSet('v4','v5')][string]$PackageVersion = 'v4',
    [switch]$MockGateway,
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
if ($PackageVersion -eq 'v5' -and $Dataset -eq 'V2') { throw 'v5 is frozen for P1A; use P1ATest for release verification.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$dockerCandidates = @(
    (Join-Path $env:LOCALAPPDATA 'Programs/DockerDesktop/resources/bin/docker.exe'),
    (Join-Path $env:ProgramFiles 'Docker/Docker/resources/bin/docker.exe')
)
$dockerExe = $dockerCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $dockerExe) { throw 'Docker CLI is not installed.' }
# The desktop app may still have the PATH from before Docker was installed.
$env:Path = (Split-Path -Parent $dockerExe) + [IO.Path]::PathSeparator + $env:Path
& $dockerExe info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker engine is not ready; start Docker Desktop first.' }
$runRoot = Join-Path $PSScriptRoot ('runs/' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + $Dataset)
if (Test-Path -LiteralPath $runRoot) { throw 'Run directory already exists.' }
New-Item -ItemType Directory -Path $runRoot | Out-Null
$output = New-Item -ItemType Directory -Path (Join-Path $runRoot 'output')
$zip = Join-Path $repo "work/03_submission/抗扰智构_code_$PackageVersion.zip"
$expanded = Join-Path $runRoot 'build'
$package = Join-Path $expanded "抗扰智构_code_$PackageVersion"
$imageTag = "b04-fusion:$PackageVersion-local"
& $dockerExe version 2>&1 | Tee-Object -FilePath (Join-Path $runRoot 'docker-version.log')
$zipHash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ($SkipBuild) {
    $currentImage = & $dockerExe image inspect $imageTag --format '{{.Id}}'
    if ($LASTEXITCODE -ne 0) { throw 'Previously built image is missing.' }
    $proof = Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'runs') -Directory | ForEach-Object {
        $manifestPath = Join-Path $_.FullName 'manifest.json'
        if (Test-Path -LiteralPath $manifestPath) { Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json }
    } | Where-Object { $_.exit_code -eq 0 -and $_.code_zip_sha256 -eq $zipHash -and $_.image_id -eq $currentImage }
    if (-not $proof) { throw 'No successful run proves that this image matches the current code ZIP.' }
    "Reused verified image $currentImage" | Set-Content -LiteralPath (Join-Path $runRoot 'build.log') -Encoding utf8
} else {
    Expand-Archive -LiteralPath $zip -DestinationPath $expanded
    & $dockerExe build --progress plain -t $imageTag $package 2>&1 | Tee-Object -FilePath (Join-Path $runRoot 'build.log')
    if ($LASTEXITCODE -ne 0) { throw "Docker build failed; see $runRoot/build.log" }
}
$inputDir = switch ($Dataset) {
    'V2' { Join-Path $repo 'B04赛题-赛题原理理解数据V2' }
    'P1AValidation' { Join-Path $repo 'work/01_baseline/p1a_time_split/validation' }
    'P1ATest' { Join-Path $repo 'B04赛题初赛A榜测试数据' }
}
$dockerArgs = @('run','--rm','--mount',"type=bind,source=$inputDir,target=/input,readonly",'--mount',"type=bind,source=$($output.FullName),target=/output",'--env','PYTHONUNBUFFERED=1')
if ($Dataset -eq 'V2') {
    $v2Model = Join-Path $repo 'work/03_submission/v4_v2_agent_model.joblib'
    if (-not (Test-Path -LiteralPath $v2Model)) { throw 'The previously trained V2 model is missing.' }
    $dockerArgs += @('--mount',"type=bind,source=$v2Model,target=/app/program/solution/model.joblib,readonly")
}
$llmReady = (-not $MockGateway) -and $env:LLM_BASE_URL -and $env:LLM_API_KEY -and $env:LLM_MODEL
if ($MockGateway) {
    $fixture = Join-Path $PSScriptRoot 'container_mock_gateway.py'
    $dockerArgs += @('--mount',"type=bind,source=$fixture,target=/checks/mock_gateway.py,readonly",'--entrypoint','python')
    if ($PackageVersion -eq 'v5') { $dockerArgs += @('--env','B04_FIXTURE_STATE_MODE=aligned') }
    Write-Output 'Testing a localhost mock gateway; no real Qwen inference.'
} elseif ($llmReady) {
    foreach ($key in @('LLM_BASE_URL','LLM_API_KEY','LLM_MODEL','LLM_USE_JSON_SCHEMA','LLM_ENABLE_THINKING')) {
        if ([Environment]::GetEnvironmentVariable($key,'Process')) { $dockerArgs += @('--env',$key) }
    }
    $dockerArgs += @('--env','LLM_AGENT_REQUIRED=1')
} else {
    $dockerArgs += @('--env','LLM_AGENT_REQUIRED=0')
    Write-Output 'No LLM credentials injected: testing the explicitly logged fallback, not real Qwen inference.'
}
if ($MockGateway) {
    $dockerArgs += @($imageTag,'/checks/mock_gateway.py')
} else {
    $dockerArgs += @($imageTag,'--task','all','--test','--out-dir','/output','--evidence-dir','/output/evidence')
}
& $dockerExe @dockerArgs 2>&1 | Tee-Object -FilePath (Join-Path $runRoot 'container.log')
$runExit = $LASTEXITCODE
$manifest = @{
    dataset=$Dataset; package_version=$PackageVersion; exit_code=$runExit; llm_configured=[bool]$llmReady; mock_gateway=[bool]$MockGateway
    code_zip_sha256=$zipHash
    image_id=(& $dockerExe image inspect $imageTag --format '{{.Id}}')
    purpose='Runtime, mounts, dependencies and result-contract verification; not independent accuracy evaluation.'
    output_dir=$output.FullName
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $runRoot 'manifest.json') -Encoding utf8
if ($runExit -ne 0) { throw "Container exited with $runExit; see $runRoot/container.log" }
foreach ($name in @('pulse_predictions.csv','object_track_links.csv','evidence/validation.log','evidence/agent_trace.json')) {
    if (-not (Test-Path -LiteralPath (Join-Path $output.FullName $name))) { throw "Missing output: $name" }
}
Write-Output "Container verification completed. Evidence: $runRoot"
