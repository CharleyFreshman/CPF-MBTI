@echo off
chcp 65001 >nul
echo ===== 一键上传 GitHub %* 上传全部 ===== 
cd /d "d:\TraeCN\Garth"
node "d:\TraeCN\Garth\upload-to-github.js" mbti
echo.
pause
