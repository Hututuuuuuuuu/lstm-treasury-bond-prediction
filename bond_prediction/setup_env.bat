@echo off
REM ============================================================
REM   BondHomework 环境创建脚本 (Windows)
REM ============================================================
REM  使用方法: 双击运行此文件，或在命令行中执行
REM    setup_env.bat
REM ============================================================

echo.
echo ============================================
echo   债券收益率预测 - 环境安装
echo   Bond Homework Environment Setup
echo ============================================
echo.

REM 检查 conda 是否可用
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] 未找到 conda 命令!
    echo.
    echo 请先安装 Anaconda 或 Miniconda:
    echo   - Anaconda: https://www.anaconda.com/download
    echo   - Miniconda: https://docs.conda.io/en/latest/miniconda.html
    echo.
    echo 或者，如果您已经安装了 Anaconda 但未加入 PATH,
    echo 请从开始菜单打开 "Anaconda Prompt" 并手动运行:
    echo   conda create -n BondHomework python=3.10
    echo   conda activate BondHomework
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo [INFO] 检测到 conda

REM 检查环境是否已存在
conda env list | findstr "BondHomework" >nul 2>&1
if %errorlevel% equ 0 (
    echo [WARN] 环境 BondHomework 已存在
    echo.
    set /p REINSTALL="是否删除并重建? (y/n): "
    if /i "%REINSTALL%"=="y" (
        echo [INFO] 删除已有环境...
        conda env remove -n BondHomework -y
    ) else (
        echo [INFO] 跳过环境创建，直接安装依赖...
        call conda activate BondHomework
        pip install -r requirements.txt
        goto :done
    )
)

echo [INFO] 创建虚拟环境 BondHomework (Python 3.10)...
conda create -n BondHomework python=3.10 -y

if %errorlevel% neq 0 (
    echo [ERROR] 环境创建失败!
    pause
    exit /b 1
)

echo [INFO] 激活环境并安装依赖...
call conda activate BondHomework

echo [INFO] 升级 pip...
python -m pip install --upgrade pip

echo [INFO] 安装 PyTorch (CPU 版本)...
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo [INFO] 安装其余依赖...
pip install -r requirements.txt

:done
echo.
echo ============================================
echo   安装完成!
echo ============================================
echo.
echo   使用方法:
echo     1. 打开 Anaconda Prompt
echo     2. conda activate BondHomework
echo     3. cd /d D:\my\ClaudeCode\first_CC\bond_prediction
echo     4. python main.py
echo.
echo   或分步运行:
echo     python main.py --step fetch       (数据采集)
echo     python main.py --step preprocess  (特征工程)
echo     python main.py --step train       (模型训练)
echo     python main.py --step backtest    (回测)
echo ============================================

pause
