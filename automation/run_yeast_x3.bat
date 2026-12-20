@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0yeast_run"
if not exist "%~dp0rerun_logs" mkdir "%~dp0rerun_logs"
set LOG=%~dp0rerun_logs

echo ==== design_yeast.py ==== > "%LOG%\yeast_discovery.txt"
type design_yeast.py >> "%LOG%\yeast_discovery.txt"
echo ==== folder before ==== >> "%LOG%\yeast_discovery.txt"
dir /b >> "%LOG%\yeast_discovery.txt"

for %%D in (checkpoints optimization evaluation) do (
  if exist "%%D" (
    if exist "%%D_preexisting" (
      echo ABORT: both %%D and %%D_preexisting exist. Resolve by hand.
      pause
      exit /b 1
    )
    ren "%%D" "%%D_preexisting"
  )
)

for %%N in (1 2 3) do (
  if exist "evaluation_rerun%%N" (
    echo SKIP run %%N -- already complete
  ) else (
    echo ==== yeast run %%N started %DATE% %TIME% ====
    python -u design_yeast.py > "%LOG%\yeast_rerun%%N_log.txt" 2>&1
    for %%D in (checkpoints optimization evaluation) do (
      if exist "%%D" ren "%%D" "%%D_rerun%%N"
    )
    echo ==== yeast run %%N finished %TIME% ====
  )
)

echo ==== sample files ==== >> "%LOG%\yeast_discovery.txt"
dir /s /b *num_1000*.txt >> "%LOG%\yeast_discovery.txt"
echo ==== done %DATE% %TIME% ==== >> "%LOG%\yeast_discovery.txt"
pause