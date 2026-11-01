# Установщик «Генератора картинок» — ставит всё сам:
# Python 3.12, PyTorch с CUDA под RTX 40 или RTX 50, библиотеки, модели и (по желанию) Ollama.
# Запуск: двойной клик по «Установка.bat». Повторный запуск безопасен — докачает недостающее.
param(
    [ValidateSet("", "40", "50")][string]$Gpu = "",   # можно задать сразу, без вопроса
    [string]$Drive = "",                               # диск для моделей, напр. D
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$Root = $PSScriptRoot

# Одна версия torch для обеих линеек, разная только сборка CUDA.
# 2.11.0 — последняя версия, собранная под cu128 (её требуют RTX 50).
$Torch = "2.11.0"
$TorchVision = "0.26.0"
$Lines = @{
    "40" = @{ Title = "RTX 40xx (4060 / 4070 / 4080 / 4090)"; Cuda = "cu126"; MinDriver = 560 }
    "50" = @{ Title = "RTX 50xx (5060 / 5070 / 5080 / 5090)"; Cuda = "cu128"; MinDriver = 570 }
}
$PyVer = "3.12.10"                    # последний выпуск 3.12 с установщиком для Windows
$OllamaModel = "qwen2.5:7b-instruct"  # тот же, что в app.py

function Step($text) { Write-Host ""; Write-Host "=== $text ===" -ForegroundColor Cyan }
function Info($text) { Write-Host $text -ForegroundColor Gray }
function Warn($text) { Write-Host $text -ForegroundColor Yellow }
function Fail($text) {
    Write-Host ""
    Write-Host "ОШИБКА: $text" -ForegroundColor Red
    Write-Host "Сделай скрин этого окна. Установку можно запустить заново — скачанное не пропадёт." -ForegroundColor Red
    exit 1
}
function Ask($question) {   # да/нет, Enter = да
    $a = Read-Host "$question [Д/н]"
    return -not ($a -match '^\s*[nн]')
}
function Run($exe, [string[]]$argList, $what) {
    & $exe @argList
    if ($LASTEXITCODE -ne 0) { Fail "$what (код $LASTEXITCODE)" }
}

function Get-NvidiaGpu {
    $ErrorActionPreference = "Continue"
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
    $out = @(& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $out[0]) { return $null }
    $name, $driver, $mem = $out[0] -split "," | ForEach-Object { $_.Trim() }
    $series = if ($name -match "RTX\s*50\d\d") { "50" } elseif ($name -match "RTX\s*40\d\d") { "40" } else { "" }
    [pscustomobject]@{
        Name = $name; Driver = $driver; DriverMajor = [int]($driver -split "\.")[0]
        VramGb = [math]::Round([double]$mem / 1024); Series = $series
    }
}

function Get-PyVersion($exe, [string[]]$pre = @()) {
    # "3.12|C:\...\python.exe" или $null, если такого Python нет
    $ErrorActionPreference = "Continue"
    try { $out = & $exe @pre -c "import sys; print('%d.%d|%s' % (sys.version_info[0], sys.version_info[1], sys.executable))" 2>$null }
    catch { return $null }
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    return @($out)[0]
}

function Find-Py312 {
    $found = @()
    if (Get-Command py -ErrorAction SilentlyContinue) { $found += Get-PyVersion "py" @("-3.12") }
    foreach ($exe in @((Join-Path $DataDir "python312\python.exe"), "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", "$env:ProgramFiles\Python312\python.exe", "python")) {
        if (Get-Command $exe -ErrorAction SilentlyContinue) { $found += Get-PyVersion $exe }
    }
    foreach ($v in $found) { if ($v -like "3.12|*") { return $v.Split("|", 2)[1] } }
    return $null
}

function Install-Python {
    $setup = Join-Path $env:TEMP "python-$PyVer-amd64.exe"
    Info "Скачиваю Python $PyVer..."
    Run "curl.exe" @("-L", "--fail", "--retry", "3", "-o", $setup, "https://www.python.org/ftp/python/$PyVer/python-$PyVer-amd64.exe") "Не удалось скачать Python"
    $target = Join-Path $DataDir "python312"
    Info "Устанавливаю Python $PyVer в $target (только для текущего пользователя, PATH не трогаю)..."
    $p = Start-Process $setup -ArgumentList "/quiet InstallAllUsers=0 TargetDir=`"$target`" Include_launcher=0 PrependPath=0 Include_test=0" -Wait -PassThru
    if ($p.ExitCode -ne 0) { Fail "Установщик Python завершился с кодом $($p.ExitCode)" }
}

function Test-Ollama {
    try { Invoke-RestMethod "http://localhost:11434/api/tags" -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Install-Ollama {
    # необязательная часть: при ошибке только предупреждаем, генератор работает и без неё
    $ErrorActionPreference = "Continue"
    $dir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
    $cmd = Get-Command ollama -ErrorAction SilentlyContinue
    $exe = if ($cmd) { $cmd.Source } else { Join-Path $dir "ollama.exe" }
    if (-not (Test-Path $exe)) {
        if (-not $env:OLLAMA_MODELS) {   # модели Ollama — тоже на выбранный диск (только при новой установке)
            $env:OLLAMA_MODELS = Join-Path $DataDir "ollama"
            [Environment]::SetEnvironmentVariable("OLLAMA_MODELS", $env:OLLAMA_MODELS, "User")
        }
        $setup = Join-Path $env:TEMP "OllamaSetup.exe"
        Info "Скачиваю Ollama..."
        & curl.exe -L --fail --retry 3 -o $setup "https://ollama.com/download/OllamaSetup.exe"
        if ($LASTEXITCODE -ne 0) { return $false }
        Info "Устанавливаю Ollama..."
        $p = Start-Process $setup -ArgumentList "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -Wait -PassThru
        if ($p.ExitCode -ne 0 -or -not (Test-Path $exe)) { return $false }
    }
    if (-not (Test-Ollama)) {   # для pull нужен запущенный сервер
        $app = Join-Path $dir "ollama app.exe"
        if (Test-Path $app) { Start-Process $app } else { Start-Process $exe -ArgumentList "serve" -WindowStyle Hidden }
        for ($i = 0; $i -lt 30 -and -not (Test-Ollama); $i++) { Start-Sleep 1 }
    }
    Info "Скачиваю модель $OllamaModel (~4.7 ГБ)..."
    & $exe pull $OllamaModel
    return ($LASTEXITCODE -eq 0)
}

# ---------------------------------------------------------------------------

Write-Host "Установка генератора картинок" -ForegroundColor Green
Info "Папка: $Root"

# --- Вопросы — все сразу, дальше установка идёт без участия ---
$gpuInfo = Get-NvidiaGpu
if ($gpuInfo) { Info "Найдена видеокарта: $($gpuInfo.Name), $($gpuInfo.VramGb) ГБ, драйвер $($gpuInfo.Driver)" }
else { Warn "Не нашёл видеокарту NVIDIA (нет nvidia-smi). Проверь, что установлен драйвер NVIDIA." }

if (-not $Gpu) {
    $default = if ($gpuInfo) { $gpuInfo.Series } else { "" }
    Write-Host ""
    Write-Host "Какая у тебя видеокарта?"
    Write-Host "  1 - $($Lines['40'].Title)"
    Write-Host "  2 - $($Lines['50'].Title)"
    $hint = switch ($default) { "40" { " [Enter = 1]" } "50" { " [Enter = 2]" } default { "" } }
    while (-not $Gpu) {
        $a = "$(Read-Host "Введи 1 или 2$hint")".Trim()
        if ($a -eq "1") { $Gpu = "40" }
        elseif ($a -eq "2") { $Gpu = "50" }
        elseif (-not $a -and $default) { $Gpu = $default }
    }
}
if ($gpuInfo -and $gpuInfo.Series -eq "50" -and $Gpu -eq "40") {
    Warn "Найдена RTX 50xx, а сборка для RTX 40 на ней не запустится — ставлю вариант для RTX 50."
    $Gpu = "50"
}
$Sel = $Lines[$Gpu]
Info "Выбрано: $($Sel.Title) -> PyTorch $Torch ($($Sel.Cuda))"

if ($gpuInfo -and $gpuInfo.DriverMajor -lt $Sel.MinDriver) {
    Start-Process "https://www.nvidia.com/Download/index.aspx"
    Fail "Драйвер NVIDIA $($gpuInfo.Driver) устарел, нужен $($Sel.MinDriver) или новее. Обнови его (страница открылась в браузере), перезагрузи ПК и запусти установку снова."
}

$extra = $false
if (-not $SkipModels) {
    Write-Host ""
    $extra = Ask "Скачать и дополнительные модели: «Фотореализм V4», «Художественный», генерация по фото-образцу (ещё ~18 ГБ)?"
}
$wantOllama = Ask "Установить Ollama — «умное улучшение» промпта (~6 ГБ)?"

# --- Диск для всего тяжёлого: venv, модели, Python ---
$dataFile = Join-Path $Root "data_dir.txt"
$prevData = if (Test-Path $dataFile) { (Get-Content $dataFile -Raw -Encoding UTF8).Trim() } else { "" }
$rootDrive = (Split-Path $Root -Qualifier).ToUpper()
$modelsGb = $(if ($SkipModels) { 0 } else { 15 }) + $(if ($extra) { 18 } else { 0 }) + $(if ($wantOllama) { 5 } else { 0 })
if (-not $Drive) {
    $disks = @(Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | Sort-Object DeviceID)
    $default = if ($prevData) { (Split-Path $prevData -Qualifier).ToUpper() } else { $rootDrive }
    Write-Host ""
    Write-Host "На какой диск ставить генератор: окружение, модели и данные (~$($modelsGb + 11) ГБ)?"
    for ($i = 0; $i -lt $disks.Count; $i++) {
        $d = $disks[$i]
        Write-Host ("  {0} - {1} {2} (свободно {3} ГБ)" -f ($i + 1), $d.DeviceID, $d.VolumeName, [math]::Floor($d.FreeSpace / 1GB))
    }
    while (-not $Drive) {
        $a = "$(Read-Host "Введи номер [Enter = $default]")".Trim()
        if (-not $a) { $Drive = $default }
        elseif ($a -match '^\d+$' -and [int]$a -ge 1 -and [int]$a -le $disks.Count) { $Drive = $disks[[int]$a - 1].DeviceID }
    }
}
$Drive = $Drive.TrimEnd(":", "\").ToUpper() + ":"
if (-not (Test-Path "$Drive\")) { Fail "Диска $Drive нет" }
$DataDir = if ($prevData -and (Split-Path $prevData -Qualifier) -eq $Drive) { $prevData } else { "$Drive\ImageGen-data" }
if ($prevData -and $prevData -ne $DataDir) {
    Warn "Раньше модели качались в $prevData — они останутся там, папку можно удалить вручную."
}
Info "Окружение, модели и данные: $DataDir"

# --- Место на диске ---
$need = @{}
$need[$Drive] = 11 + $modelsGb   # venv ~7, Python и кэш pip ~4, модели
if ($wantOllama) { $need[(Split-Path $env:LOCALAPPDATA -Qualifier).ToUpper()] += 2 }   # сама программа Ollama
foreach ($d in $need.Keys) {
    $free = [math]::Floor((Get-PSDrive $d.TrimEnd(":")).Free / 1GB)
    if ($free -lt $need[$d]) {
        Warn "На диске $d свободно $free ГБ, а нужно примерно $($need[$d]) ГБ."
        if (-not (Ask "Продолжить всё равно?")) { exit 1 }
    }
}

# Всё тяжёлое — в $DataDir; путь из data_dir.txt читают «Генератор картинок.bat», app.py и download_models.py
$VenvDir = Join-Path $DataDir "venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
try {
    New-Item -ItemType Directory -Force $DataDir | Out-Null
    [IO.File]::WriteAllText($dataFile, $DataDir, (New-Object Text.UTF8Encoding $false))
} catch { Fail "Не удалось создать папку $DataDir" }
$env:HF_HOME = Join-Path $DataDir "huggingface"
$env:TORCH_HOME = Join-Path $DataDir "torch"
$env:PIP_CACHE_DIR = Join-Path $DataDir "pip-cache"

# --- 1. Python 3.12 ---
Step "1/6 Python 3.12"
$py = Find-Py312
if (-not $py) {
    Install-Python
    $py = Find-Py312
    if (-not $py) { Fail "Python $PyVer установился, но не находится" }
}
Info "Python: $py"

# --- 2. Окружение venv ---
Step "2/6 Окружение venv"
if (Test-Path $VenvPy) {
    $v = Get-PyVersion $VenvPy
    if ($v -notlike "3.12|*") {
        Warn "Старое окружение не подходит ($(if ($v) { $v.Split('|')[0] } else { 'сломано' })) — пересоздаю."
        Remove-Item $VenvDir -Recurse -Force
    }
}
if (-not (Test-Path $VenvPy)) {
    Run $py @("-m", "venv", $VenvDir) "Не удалось создать окружение venv"
}
Run $VenvPy @("-m", "pip", "install", "--upgrade", "pip") "Не удалось обновить pip"

# --- 3. PyTorch под выбранную линейку ---
Step "3/6 PyTorch $Torch ($($Sel.Cuda)) — ~3 ГБ, это надолго"
$torchPins = @("torch==$Torch+$($Sel.Cuda)", "torchvision==$TorchVision+$($Sel.Cuda)")
Run $VenvPy (@("-m", "pip", "install") + $torchPins + @("--index-url", "https://download.pytorch.org/whl/$($Sel.Cuda)")) "Не удалось установить PyTorch"

# --- 4. Остальные библиотеки; torch закреплён, чтобы pip не подменил его на версию без CUDA ---
Step "4/6 Библиотеки"
$pinFile = Join-Path $env:TEMP "imagegen-torch-pin.txt"
Set-Content $pinFile $torchPins -Encoding Ascii
Run $VenvPy @("-m", "pip", "install", "-r", (Join-Path $Root "requirements.txt"), "-c", $pinFile) "Не удалось установить библиотеки"

# --- 5. Проверка, что PyTorch реально считает на видеокарте ---
Step "5/6 Проверка видеокарты"
& $VenvPy -c "import torch; x = torch.ones(8, device='cuda'); assert (x * 2).sum().item() == 16; print('OK:', torch.__version__, '|', torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch не может работать с видеокартой. Проверь, что выбрана правильная линейка (RTX 40/50) и драйвер NVIDIA свежий." }

# --- 6. Модели ---
if ($SkipModels) {
    Step "6/6 Модели — пропущено (-SkipModels)"
} else {
    Step "6/6 Модели (~15 ГБ$(if ($extra) { ' + ~18 ГБ дополнительных' })) — это надолго"
    $dl = @((Join-Path $Root "download_models.py"))
    if ($extra) { $dl += "--extra" }
    Run $VenvPy $dl "Не удалось скачать модели (проверь интернет и место на диске)"
}

if ($wantOllama) {
    Step "Ollama"
    if (Install-Ollama) { Info "Ollama готова." }
    else { Warn "Ollama не установилась — генератор работает и без неё, просто без «умного» промпта." }
}

# --- Старое окружение в папке проекта (от прошлых версий установщика) больше не нужно ---
$oldVenv = Join-Path $Root "venv"
if ((Test-Path $oldVenv) -and ((Resolve-Path $oldVenv).Path -ne (Resolve-Path $VenvDir).Path)) {
    if (Ask "В папке проекта осталось старое окружение venv (~7 ГБ). Удалить?") {
        try { Remove-Item $oldVenv -Recurse -Force; Info "Старое окружение удалено." }
        catch { Warn "Не удалось удалить $oldVenv — удали папку вручную." }
    }
}

# --- Ярлык на рабочем столе ---
try {
    $lnk = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath("Desktop")) "Генератор картинок.lnk"))
    $lnk.TargetPath = Join-Path $Root "Генератор картинок.bat"
    $lnk.WorkingDirectory = $Root
    $lnk.Save()
    $shortcut = "ярлык «Генератор картинок» на рабочем столе"
} catch {
    $shortcut = "«Генератор картинок.bat» в папке проекта"
}

Write-Host ""
Write-Host "Готово! Запуск: $shortcut." -ForegroundColor Green
Write-Host "Окружение, модели и данные лежат в $DataDir" -ForegroundColor Green
Write-Host "Интерфейс сам откроется в браузере: http://localhost:5001" -ForegroundColor Green
