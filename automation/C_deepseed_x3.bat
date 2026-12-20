@echo off
cd /d "%~dp0demo\demo5"
if not exist "%~dp0rerun_logs" mkdir "%~dp0rerun_logs"
for %%N in (1 2 3) do (
  echo === DeepSEED run %%N of 3 -- started %TIME% ===
  if exist checkpoints ren checkpoints checkpoints_prev_%%N
  python -u demo5_deepseed_fixed.py --stage constitutive
  python -u demo5_deepseed_fixed.py --stage analysis   > "%~dp0rerun_logs\deepseed_r%%N_analysis.txt" 2>&1
  python -u demo5_deepseed_fixed.py --stage trajectory > "%~dp0rerun_logs\deepseed_r%%N_traj.txt" 2>&1
  if exist checkpoints ren checkpoints checkpoints_deepseed_r%%N
  echo === run %%N finished %TIME% ===
)
pause