@echo off
cd /d "%~dp0"
chcp 65001 >nul
python -X utf8 advanced_course_rag_system.py --llm offline serve
pause
