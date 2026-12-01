@echo off
cd /d %~dp0
python -m velox_post.app.wizard
if errorlevel 1 pause
