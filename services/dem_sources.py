"""30 m-class DEM choices. Auxiliary vegetation and soil products are shared."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import os
import rasterio

from services.pine_online import CACHE, get

SOURCES = {"cop30": "Copernicus GLO-30 (AWS)", "cop30_azure": "Copernicus GLO-30 (Azure)",
           "nasadem": "NASADEM 30 m (NASA / Azure)", "3dep": "USGS 3DEP 30 m (USA)"}


def tile_id(lat, lon):
    return f"{'n' if lat>=0 else 's'}{abs(lat):02d}{'w' if lon<0 else 'e'}{abs(lon):03d}"


def alternate_tile(lat, lon, source, progress):
    tile = tile_id(lat,lon)
    folder = CACHE / source
    target = folder / (tile + ".tif")
    if target.is_file():
        return target
    folder.mkdir(parents=True,exist_ok=True)
    if source == "3dep":
        nw = tile_id(lat+1,lon)
        url = f"https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current/{nw}/USGS_1_{nw}.tif"
    elif source in ("nasadem","cop30_azure"):
        if source == "nasadem":
            collection = "nasadem"
            url = f"https://nasademeuwest.blob.core.windows.net/nasadem-cog/v001/NASADEM_HGT_{tile}.tif"
        else:
            collection = "cop-dem-glo-30"
            code = f"{tile[:3].upper()}_00_{tile[3:].upper()}_00"
            url = f"https://elevationeuwest.blob.core.windows.net/copernicus-dem/COP30_hh/Copernicus_DSM_COG_10_{code}_DEM.tif"
        with get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}") as res:
            res.raise_for_status()
            url += "?" + res.json()["token"]
    else:
        raise ValueError(f"Unknown DEM: {source}")
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)/"tile.tif"
        try:
            with get(url,headers={"Range":"bytes=0-0"},stream=True) as res:
                if res.status_code == 404:
                    return None
                res.raise_for_status()
                with path.open("wb") as out:
                    if res.status_code == 206:
                        from services.pine_dem import block
                        match = re.fullmatch(r"bytes 0-0/(\d+)", res.headers.get("Content-Range",""))
                        if not match or not 0 < int(match[1]) <= 192*1024**2:
                            raise ValueError("Unexpected DEM tile size")
                        size, etag = int(match[1]),res.headers.get("ETag")
                        with ThreadPoolExecutor(5) as pool:
                            jobs = {pool.submit(block,url,p,min(size,p+1024**2)-1,etag):p for p in range(0,size,1024**2)}
                            done = 0
                            for future in as_completed(jobs):
                                chunk,_ = future.result()
                                out.seek(jobs[future])
                                out.write(chunk)
                                done += len(chunk)
                                progress(.96*done/size)
                    else:
                        size = int(res.headers.get("Content-Length",0))
                        for part in res.iter_content(256*1024):
                            out.write(part)
                            if out.tell() > 192*1024**2:
                                raise ValueError("Unexpected DEM tile size")
                            if size:
                                progress(min(.96,.96*out.tell()/size))
                        if size and out.tell() != size:
                            raise OSError("Incomplete DEM tile")
        except OSError as exc:
            # Do not put temporary Azure credentials in a user-facing URL or log.
            status = getattr(getattr(exc,"response",None),"status_code",None)
            raise OSError(f"{SOURCES[source]}: {tile}, download failed ({status or type(exc).__name__})") from None
        with rasterio.open(path) as ds:
            if ds.crs is None or not ds.crs.is_geographic or abs(abs(ds.transform.e)*3600-1) > .01:
                raise ValueError(f"{source}: expected native 1 arc-second latitude spacing")
            if not (ds.bounds.left <= lon+.5 <= ds.bounds.right and ds.bounds.bottom <= lat+.5 <= ds.bounds.top):
                raise ValueError(f"{source}: tile georeference mismatch")
        os.replace(path,target)
    return target
