@echo off
if "%PY%"=="" set PY=python
set DATA=%~1
if "%DATA%"=="" set DATA=..\..\P²¨Êý¾Ý\npy
set EPOCHS=%~2
if "%EPOCHS%"=="" set EPOCHS=30
%PY% train_code\train.py --data_dir "%DATA%" --save_dir checkpoints --exp_name final --epochs %EPOCHS% --batch_size 32 --lr 6e-4 --amp 0 --amp_eval 0
