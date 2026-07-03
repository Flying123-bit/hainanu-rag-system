@echo off
cd /d "%~dp0"
chcp 65001 >nul
python -X utf8 advanced_course_rag_system.py --llm offline audit "海南大学分数线应该怎样查询？"
pause
