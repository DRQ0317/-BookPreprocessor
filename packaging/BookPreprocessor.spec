from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("rapidocr_onnxruntime")
a = Analysis(["../src/book_preprocessor/app.py"], pathex=["../src"], binaries=[], datas=datas, hiddenimports=["rapidocr_onnxruntime"], excludes=["torch", "matplotlib"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="BookPreprocessor", console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=True, name="BookPreprocessor")
