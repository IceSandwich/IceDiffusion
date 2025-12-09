@echo off

if defined PREMAKE_PATH (
    CALL "%PREMAKE_PATH%\premake5.exe" vs2022
) else (
    echo Please set PREMAKE_PATH environment variable!
)
PAUSE