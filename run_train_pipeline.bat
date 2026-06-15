@echo off
python .\src\preprocess\build_features.py || exit /b %errorlevel%
python .\src\preprocess\sequence_builder.py || exit /b %errorlevel%
python .\train\train_stacking.py || exit /b %errorlevel%
