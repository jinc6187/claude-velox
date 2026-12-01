@echo off
cd /d %~dp0
python -m velox_post.app.gui
if errorlevel 1 pause
