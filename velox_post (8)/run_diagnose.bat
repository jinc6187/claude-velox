@echo off
cd /d %~dp0
rem EMD 파일을 이 bat 위로 끌어다 놓거나: run_diagnose.bat 파일.emd
python -m velox_post.diagnose %1
pause
