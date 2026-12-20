@rem run_all.bat
@echo off
chcp 65001 >nul
setlocal

rem  Полный цикл воспроизведения эксперимента:
rem    установка зависимостей -> основной эксперимент -> анализ ->
rem    абляции RL -> сравнение абляций -> таблицы -> графики
rem
rem  Запуск:            run_all.bat
rem  С логом в файл:    run_all.bat > log.txt 2>&1
rem
rem  Файл сохранён в UTF-8. Если вместо русского текста мусор,
rem  замените "chcp 65001" на "chcp 1251" и пересохраните в Windows-1251.

rem ---------------------------------------------------------------------------
rem  ПАРАМЕТРЫ. Правьте здесь.
rem ---------------------------------------------------------------------------
set N_RUNS=30
set SEED0=2000
set ABL_RUNS=30
set ABL_SEED0=2000
set WORKERS=4
set OUT_DIR=results
set ABL_DIR=results_ablation
set ABLATIONS=gamma0 gamma05 gamma099 no_tail_shield oracle_pretrain bandit_shield
set ABL_COMPARE=gamma0 gamma05 gamma099 no_tail_shield oracle_pretrain bandit_shield
set USE_VENV=1
set SKIP_INSTALL=0
set RUN_TUNE=0
set RUN_ENV_CHECK=0

set LOG_DIR=logs
set REQ=requirements.txt
set CFG=configs\config.yaml
set PY=python

set PKGS=numpy pandas scipy scikit-learn torch PyYAML matplotlib seaborn statsmodels joblib lightgbm pytest

echo ===========================================================================
echo  Воспроизведение эксперимента: IoT / NewSQL routing
echo  N_RUNS=%N_RUNS%  SEED0=%SEED0%  ABL_RUNS=%ABL_RUNS%  WORKERS=%WORKERS%
echo ===========================================================================

if not exist "%CFG%" goto no_cfg
if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

rem --- 1. Проверка Python -----------------------------------------------------
echo [1/9] проверка Python
where python >nul 2>&1
if errorlevel 1 goto no_python
python -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,10) else 1)"
if errorlevel 1 goto old_python

rem --- 2. Виртуальное окружение -----------------------------------------------
if "%USE_VENV%"=="0" goto sys_python
if exist ".venv\Scripts\python.exe" goto venv_ready
echo       создаю виртуальное окружение .venv
python -m venv .venv
if errorlevel 1 goto fail
:venv_ready
set PY=.venv\Scripts\python.exe
echo       используется %PY%
goto install

:sys_python
echo       используется системный Python (USE_VENV=0)

rem --- 3. Зависимости ---------------------------------------------------------
:install
if "%SKIP_INSTALL%"=="1" goto imports
echo [2/9] установка зависимостей, лог: %LOG_DIR%\pip.log
"%PY%" -m pip install --upgrade pip >> "%LOG_DIR%\pip.log" 2>&1
if exist "%REQ%" (
    "%PY%" -m pip install -r "%REQ%" >> "%LOG_DIR%\pip.log" 2>&1
) else (
    echo       %REQ% не найден, ставлю пакеты по списку
    "%PY%" -m pip install %PKGS% >> "%LOG_DIR%\pip.log" 2>&1
)
if errorlevel 1 goto pip_fail

:imports
echo [2/9] проверка импортов
"%PY%" -c "import numpy, pandas, scipy, sklearn, torch, yaml, matplotlib, seaborn, statsmodels"
if errorlevel 1 goto import_fail

rem --- 4. Тесты (не критично для пайплайна) -----------------------------------
if not exist "tests" goto env_check
echo [3/9] юнит-тесты
"%PY%" -m pytest tests -q
if errorlevel 1 echo       [ПРЕДУПРЕЖДЕНИЕ] тесты не прошли, продолжаю

rem --- 5. Проверка среды (по умолчанию выключена) -----------------------------
:env_check
if "%RUN_ENV_CHECK%"=="0" goto tune
echo [4/9] проверка невырожденности среды
"%PY%" -m experiments.check_environment
if errorlevel 1 goto fail

rem --- 6. Подбор порога (по умолчанию выключен) -------------------------------
:tune
if "%RUN_TUNE%"=="0" goto main
echo [5/9] подбор порога cost_threshold на tuning-сидах
"%PY%" -m experiments.tune_cost_threshold --tag final
if errorlevel 1 goto fail
echo.
echo ВНИМАНИЕ: откройте %OUT_DIR%\tune_threshold_final_summary.csv, найдите строку
echo с is_best=True и впишите её threshold в %CFG% (baselines.cost_threshold).
echo Затем запустите run_all.bat снова с RUN_TUNE=0.
echo.
pause
goto done

rem --- 7. Основной эксперимент и анализ ---------------------------------------
:main
echo [6/9] основной эксперимент: %N_RUNS% прогонов, сиды %SEED0% и далее
"%PY%" -m experiments.run_experiment --n-runs %N_RUNS% --seed0 %SEED0% --out-dir "%OUT_DIR%" --workers %WORKERS% --resume
if errorlevel 1 goto fail

echo [6/9] анализ результатов
"%PY%" -m experiments.analyze_results --results-dir "%OUT_DIR%"
if errorlevel 1 goto fail
"%PY%" -m experiments.paired_stats --results-dir "%OUT_DIR%"
if errorlevel 1 goto fail

rem --- 8. Абляции RL ----------------------------------------------------------
echo [7/9] абляции: %ABLATIONS% x %ABL_RUNS% эпизодов
"%PY%" -m experiments.run_rl_ablations --ablations %ABLATIONS% --n-runs %ABL_RUNS% --seed0 %ABL_SEED0% --out-dir "%ABL_DIR%" --workers %WORKERS% --resume
if errorlevel 1 goto fail
"%PY%" -m experiments.compare_ablation --main "%OUT_DIR%" --ablation-dir "%ABL_DIR%" --variants %ABL_COMPARE% --refs rl_dqn cost_threshold bandit_lints gbm_static
if errorlevel 1 goto fail

rem --- 9. Таблицы и графики ---------------------------------------------------
echo [8/9] сравнительные таблицы
"%PY%" -m experiments.build_presentation_tables
if errorlevel 1 echo       [ПРЕДУПРЕЖДЕНИЕ] build_presentation_tables завершился с ошибкой

echo [9/9] графики
"%PY%" -m experiments.make_plots --results-dir "%OUT_DIR%"
if errorlevel 1 echo       [ПРЕДУПРЕЖДЕНИЕ] make_plots завершился с ошибкой

:done
echo.
echo ===========================================================================
echo  Готово. Где что лежит:
echo    %OUT_DIR%\episode_summary.csv   метрики по прогонам
echo    %OUT_DIR%\hypothesis_test.csv   условия гипотезы
echo    %OUT_DIR%\paired_stats.csv      парные сравнения (t, Уилкоксон, Холм)
echo    %OUT_DIR%\figures\              графики
echo    %OUT_DIR%\tables\               сравнительные таблицы
echo    %ABL_DIR%\compare.csv           сравнение абляций с базовым RL
echo ===========================================================================
goto end

rem ===========================================================================
rem  Ошибки
rem ===========================================================================
:no_cfg
echo [ОШИБКА] не найден %CFG%. Запускайте файл из корня репозитория.
goto end

:no_python
echo [ОШИБКА] python не найден в PATH. Установите Python 3.10+ и добавьте его в PATH.
goto end

:old_python
echo [ОШИБКА] нужен Python 3.10 или новее.
goto end

:pip_fail
echo [ОШИБКА] не удалось установить зависимости. Подробности: %LOG_DIR%\pip.log
goto end

:import_fail
echo [ОШИБКА] не все библиотеки импортируются.
echo           Проверьте установку: "%PY%" -m pip install %PKGS%
goto end

:fail
echo.
echo [ОШИБКА] шаг завершился с кодом %ERRORLEVEL%. Пайплайн остановлен.
echo          Уже посчитанные результаты сохранены в %OUT_DIR% и %ABL_DIR%.
goto end

:end
endlocal
