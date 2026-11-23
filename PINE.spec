from pathlib import Path
import importlib.util
from PyInstaller.utils.hooks import collect_all
root = Path(SPECPATH)
whitebox = importlib.util.find_spec('whitebox')
if not whitebox or not (Path(whitebox.origin).parent / 'whitebox_tools.exe').is_file():
    raise RuntimeError('WhiteboxTools binary missing; complete the WhiteboxTools step in README.md before building.')
datas = [(str(root / 'ui' / k), 'ui/'+k) for k in ('resources','locales')]
binaries = []
hidden = ['rasterio._features','rasterio._fill','rasterio.vrt','matplotlib.backends.backend_agg']
for module in ('rasterio','whitebox','pyproj','certifi'):
    d,b,h = collect_all(module)
    if module == 'whitebox':
        d = [(src,dest) if Path(src).name != 'settings.json' else
             (str(root/'app_runtime'/'whitebox_defaults'/'settings.json'), dest) for src,dest in d]
    datas.extend(d); binaries.extend(b); hidden.extend(h)
import site
for folder in site.getsitepackages():
    for sub, patterns in [('torch/lib',('cudart64*.dll','cublas*64*.dll','cufft64*.dll','cudnn*64*.dll','zlibwapi.dll')),('tensorrt_libs',('nvinfer*.dll','nvonnxparser*.dll'))]:
        for pattern in patterns:
            binaries.extend((str(p),'onnxruntime/capi') for p in (Path(folder)/sub).glob(pattern))
a = Analysis([str(root/'main.py')],pathex=[str(root)],binaries=binaries,datas=datas,hiddenimports=hidden,
             excludes=['torch','torchvision','onnx','pandas','geopandas','xarray','scipy','pytest','IPython'])
pyz = PYZ(a.pure)
exe = EXE(pyz,a.scripts,[],exclude_binaries=True,name='PINE',console=False,upx=False,icon=str(root/'ui'/'resources'/'icon.png'))
coll = COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='PINE')
