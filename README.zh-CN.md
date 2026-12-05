# PINE 山洪模拟

[English](README.md) | **简体中文**

**PINE 使用教程（哔哩哔哩）** · [P1 中文原声](https://www.bilibili.com/video/BV1m9kYzYEe6/?p=1) · [P2 英文配音](https://www.bilibili.com/video/BV1m9kYzYEe6/?p=2)

PINE 是一款 Windows 桌面软件，用于预测山洪逐小时的水深和流速。预训练的水文水动力代理模型支持**零样本泛化**：面对训练中未见过的降雨过程和下垫面条件，无需重新训练即可预测。**推理速度可达参考水文水动力模型的数百倍**；具体加速比取决于硬件和计算任务，不包括下载数据或准备地形的时间。

**安装依赖后即可开箱使用。** 源码包自带预训练模型（`models/final.onnx`）和一个[可直接预测的示例](data/examples/example/)。首次试跑无需训练模型，也不用另行下载地形或降雨，可以离线完成。源码包不附带预编译 EXE、运行库或地理数据库。

**许可证：** PINE 自行编写的应用代码、测试和构建脚本采用 [GPL-3.0-only](LICENSE)。你可以下载模型，用 PINE 运行示例或预测自己的流域。模型和示例不适用源码的 GPL 许可证，详见[授权范围说明](LICENSE-SCOPE.md)。

**界面语言：** 未主动选择其他语言时，PINE 默认显示英文。可在主窗口右上角切换语言，下次启动会沿用你的选择。

## 运行示例

1. **打开 PINE。** 如果拿到的是编译后的发布版，双击 `PINE.exe`；如果拿到的是源码，先按下方的 [Windows 环境与编译](#windows-环境与编译) 操作。依赖、模型和示例就绪后，即可离线运行。
2. **选择输入。** 点击**选择输入文件夹**，选中 `data/examples/example`。静态数据和逐小时降雨已备好，首次试跑不需要重新生成。
3. **预测 24 步。** 将**预测步数**设为 **24**，点击**开始预测**。完成后，在**结果展示**中选择时刻，查看水深图、流速图或断面。要尝试不同降雨，请先复制示例文件夹并改名。

**示例数据含义。** 地形是真实的，网格为 1000 × 1000、格距 30 米，经过两次填洼。降雨为 **24 小时合成移动雨带**，全网格平均累计约 103 毫米，单像元最大小时雨量约 18 毫米。时间是相对小时，不对应某个历史日期。[降雨生成脚本](tools/generate_example_rain.py)不读取任何雨量站记录。示例用于试跑流程，不能用来验证真实洪水的预测精度。

## Windows 环境与编译

**获取完整源码。** 最简单的方法是在 [Releases](https://github.com/DJC2022205103/PINE-for-flashflood/releases) 下载名为 `PINE-1.3.2-source.zip` 的附件并解压，其中含模型和示例数组。也可以安装 Git 和 Git LFS，然后执行：

```powershell
git lfs install
git clone https://github.com/DJC2022205103/PINE-for-flashflood.git
cd PINE-for-flashflood
git lfs pull
```

不要把 GitHub 自动生成的 “Source code (zip)” 当作完整包，它可能只有大文件的指针。

**安装依赖。** 在 Windows x64 上安装 64 位 Python 3.9，在源码根目录打开 PowerShell，执行下方命令。无需激活虚拟环境。首次安装需联网获取 Python 依赖和 WhiteboxTools 原生可执行文件。

```powershell
py -3.9 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -c "from whitebox.whitebox_tools import download_wbt; download_wbt()"
& $py -m unittest discover -s tests -v
```

**直接运行源码：** 在同一个 PowerShell 窗口执行 `& $py main.py`，无需先编译 EXE。

**编译发布版：** 测试通过后，在同一个窗口执行下方命令。它们会构建 EXE，并将模型和三个示例输入文件复制到发布目录。

```powershell
& $py -m PyInstaller --noconfirm PINE.spec
if ($LASTEXITCODE -ne 0) { throw "EXE build failed" }
Copy-Item -LiteralPath '.\LICENSE', '.\LICENSE-SCOPE.md' -Destination '.\dist\PINE\' -ErrorAction Stop
New-Item -ItemType Directory -Force .\dist\PINE\models | Out-Null
Copy-Item -LiteralPath .\models\final.onnx -Destination .\dist\PINE\models\final.onnx -Force
$demo = ".\dist\PINE\data\examples\example"
New-Item -ItemType Directory -Force $demo | Out-Null
foreach ($file in "static_data.npy", "rainfall.npy", "grid_meta.json") {
    Copy-Item -LiteralPath ".\data\examples\example\$file" -Destination $demo -Force
}
```

**分发整个 `dist/PINE/` 文件夹**，不要只复制 EXE。同目录下保留 `_internal/`、`models/` 和示例数据。解压到可写位置后再启动。

```text
dist/PINE/
  PINE.exe
  LICENSE
  LICENSE-SCOPE.md
  _internal/
  models/final.onnx
  data/examples/example/
    static_data.npy
    rainfall.npy
    grid_meta.json
```

## 流域操作

**准备地形。** 在**数据准备**中填写流域名称、经度和纬度，指定坐标代表流域中心还是出口，选择下垫面来源，再点击**生成静态数据**。进度条显示下载及处理阶段。预测和断面使用同一份两次填洼后的地形。

**准备降雨。** 手写模式输入逐小时雨量（毫米），如 `0 5 12 3`。在线模式输入 UTC 整点，含开始、不含结束（08:00 至 11:00 得到三帧）。鼠标悬停在年、月、日或小时上，可滚动调整该部分。点击**生成降雨数据**。更新已有流域时只填原名称，经纬度留空。

**开始预测。** 点击**选择输入文件夹**选择流域，或用**选择所有文件夹**选中全部可预测流域。核对**预测步数**和**计算设备**后点击**开始预测**。全零降雨流域会跳过。勾选**结果覆盖**会替换该流域原结果；取消勾选则保留多次运行。需要 GIS 栅格时勾选**输出 tif**。

**查看与导出。** 在**结果展示**中选择时刻，按坐标查询点值，或输入起终点绘制断面。可导入已有结果、保存点位与断面，或通过**图片导出**生成对比图。累计降雨是逐小时输入之和，不是水深。重新导入结果时，需保留与该次预测匹配的静态输入才能查看地形相关图。

## 文件与排查

请将预测数组、对应的 `_meta.json` 和 `_rainfall.npy` 快照保存在同一目录。快照记录该次预测实际使用的逐小时归一化降雨，包括雨量输入结束后模型按零处理的预测步。重新导入时校验预测结果和快照，不读取流域目录里后来更新的降雨。没有可验证快照的旧结果仍可看水深与流速，但不能绘制雨量；两份结果只有在对应时段降雨一致时才能绘制共用雨量的对比图。缺少有效网格信息时只按像元显示，不提供经纬度查询或 GeoTIFF 导出。

`data/examples/<流域名>/` 保存静态数组、降雨数组和网格元数据；`data/output/` 保存预测数组、空间元数据和可选的栅格输出。保存的点位与断面分别位于 `data/points/`、`data/cross_sections/`。

**网络与缓存。** 使用已备好的输入可离线预测；获取新数据时须能访问相应服务。关闭软件后可清理下载缓存 `temp/online-v1/`，不会删除已生成的流域。

**缺少模型。** 检查 EXE 同目录（源码运行时为源码根目录）下的 `models/final.onnx` 是否存在，确认不是 Git LFS 指针或带有重复扩展名。文件应为 **133,329,436 字节**，SHA-256 应与下方数值一致。

**缺少 WhiteboxTools。** 只安装 Python 包不够。若未能下载原生可执行文件，请先在构建环境内完成安装，再重新编译。

**CPU 还是 GPU？** 软件支持 CPU 预测。使用 NVIDIA 加速需要兼容的显卡驱动，以及与所用 ONNX Runtime 匹配的 CUDA/cuDNN 库。构建脚本收集构建环境内可用的相关库，但不会安装驱动。在 `logs/app.log` 检查实际会话执行器；若只有 `CPUExecutionProvider`，则使用的是 CPU。

```powershell
Get-FileHash .\models\final.onnx -Algorithm SHA256
# SHA-256: f6d3d82867f02df72b64de2109b20a4baca881d10227dd2a5a1444ac6116fd96
Get-Content .\logs\app.log -Encoding UTF8 -Tail 40 -Wait
```

## 数据来源与限制

**高程。** 可选 [Copernicus GLO-30（AWS）][glo]、[Azure 镜像][azure]、[NASADEM][nasa] 和 [USGS 3DEP][usgs]。覆盖范围各异，3DEP 适用于美国有覆盖的区域。输出网格为 30 米，并不代表各数据源的原始分辨率均为 30 米。

**植被与土壤。** 使用 [MODIS LAI][lai] 和 OpenLandMap 的[砂粒][sand]、[黏粒][clay]与[有机碳][carbon]产品。植被采用固定参考期，不是实时观测。来源和缺测处理记录于 `grid_meta.json`；海洋、冰盖或覆盖不足的区域可能无法生成数据。

**全球逐小时降雨。** 历史时段读取流域覆盖的 [ERA5 0.25° 格点][archive]，将每个模型像元匹配到最近的原始格点。近期的 [Open-Meteo][recent] 和未来的 [MET Norway][met]（CC BY 4.0）按最多 5 × 5 个子区域分别取数。点击“查看降雨分布”可查看每小时雨量和全时段累计雨量。30 米显示网格沿用气象来源的空间信息；无雨或原始雨量相同的区域会显示同色。请遵守各来源的署名要求和[服务条款][terms]。

**美国历史格点降雨。** 通过 [Iowa Environmental Mesonet][iem] 获取 NOAA Stage IV，可为美国本土连续区域提供具有空间差异的逐小时降水。将约 4 公里的网格映射到 30 米不会增加实际降雨细节。每小时来源见 `rainfall_online_report.json`。预测结果用于分析，不代替官方预警。

## 源码导航

`main.py`：程序入口；`ui/`：界面、翻译与图标；`services/`：数据下载和地形处理；`core/`：输入、ONNX 推理和结果处理。

`app_runtime/`：运行路径与日志；`tests/`：测试；`PINE.spec`：PyInstaller 构建配置。源码、模型、示例数据、第三方运行库及在线数据的再分发权限须分别核对。

[glo]: https://registry.opendata.aws/copernicus-dem/
[azure]: https://planetarycomputer.microsoft.com/dataset/cop-dem-glo-30
[nasa]: https://planetarycomputer.microsoft.com/dataset/nasadem
[usgs]: https://www.usgs.gov/3d-elevation-program/about-3dep-products-services
[lai]: https://modis.ornl.gov/rst/ui/
[sand]: https://doi.org/10.5281/zenodo.2525662
[clay]: https://doi.org/10.5281/zenodo.2525663
[carbon]: https://doi.org/10.5281/zenodo.2525553
[archive]: https://open-meteo.com/en/docs/historical-weather-api
[recent]: https://open-meteo.com/en/docs
[met]: https://api.met.no/weatherapi/locationforecast/2.0/documentation
[terms]: https://open-meteo.com/en/terms
[iem]: https://mesonet.agron.iastate.edu/iemre/
