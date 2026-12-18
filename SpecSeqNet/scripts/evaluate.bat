@echo off
if "%PY%"=="" set PY=python
set DATA=%~1
if "%DATA%"=="" set DATA=..\..\P²¨Êý¾Ý\npy
%PY% test_code\evaluate.py --data_dir "%DATA%" --checkpoint checkpoints\final_best.pt --split val
