@echo off
where py >nul 2>nul
if %ERRORLEVEL%==0 (
  py -3.12 manage.py runserver
) else (
  python manage.py runserver
)
pause
