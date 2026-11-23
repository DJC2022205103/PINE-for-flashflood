"""Download intersecting native TIFF blocks; retain only the georeferenced crop."""
import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio
from PIL import Image
from rasterio.windows import Window

from services.pine_online import CACHE, get


def block(url, start, end, etag=None):
    headers = {"Range":f"bytes={start}-{end}"}
    if etag:
        headers["If-Match"] = etag
    for attempt in range(3):
        try:
            with get(url, headers=headers, stream=True) as response:
                if response.status_code == 404:
                    raise FileNotFoundError(url)
                cr = response.headers.get("Content-Range","")
                if response.status_code != 206 or not cr.startswith(f"bytes {start}-{end}/"):
                    raise IOError("Invalid DEM byte range: "+cr)
                data = response.content
                if len(data) != end-start+1:
                    raise IOError("Truncated DEM download")
                return data, response.headers.get("ETag")
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == 2:
                raise


def native_crop(south, west, resolution, bbox, progress=lambda f: None):
    if resolution != 30:
        raise ValueError("Only GLO-30 is supported")
    code = "10"
    name = f"Copernicus_DSM_COG_{code}_{'N' if south>=0 else 'S'}{abs(south):02}_00_{'E' if west>=0 else 'W'}{abs(west):03}_00_DEM"
    cache_id = hashlib.sha256(repr(bbox).encode()).hexdigest()[:18]
    target = CACHE / f"{name}-{cache_id}.tif"
    if target.exists():
        return target
    CACHE.mkdir(parents=True,exist_ok=True)
    url = f"https://copernicus-dem-{resolution}m.s3.amazonaws.com/{name}/{name}.tif"
    try:
        header, etag = block(url,0,32767)
    except FileNotFoundError:
        return None
    with Image.open(BytesIO(header)) as im:
        width,height = im.size
        tw,th = (int(im.tag_v2[k]) for k in (322,323))
        offsets,counts = (tuple(im.tag_v2[k]) for k in (324,325))
    with TemporaryDirectory(dir=CACHE) as tmp:
        partial = Path(tmp)/"blocks.tif"
        partial.write_bytes(header)
        with rasterio.open(partial) as ds:
            tr = ds.transform
            left, bottom, right, top = bbox
            if left>right:
                left,right = (left,180) if west>=0 else (-180,right)
            col,row = ~tr*(left,top)
            endcol,endrow = ~tr*(right,bottom)
            x0,y0 = max(0,math.floor(col)-2),max(0,math.floor(row)-2)
            x1,y1 = min(width,math.ceil(endcol)+2),min(height,math.ceil(endrow)+2)
            if x0>=x1 or y0>=y1:
                return None
            # Outlet delineation usually downloaded the entire smaller model window already.
            first_xy, last_xy = tr*(x0+.5,y0+.5), tr*(x1-.5,y1-.5)
            for candidate in CACHE.glob(name + "-*.tif"):
                with rasterio.open(candidate) as existing:
                    a,b = existing.index(*first_xy)
                    c,d = existing.index(*last_xy)
                    if 0 <= a <= c < existing.height and 0 <= b <= d < existing.width:
                        # GDAL's reprojection can vary with the source extent; recreate
                        # the exact native window a cold range download would produce.
                        win = Window(x0,y0,x1-x0,y1-y0)
                        crop = Path(tmp)/"crop.tif"
                        with rasterio.open(crop,"w",driver="GTiff",dtype=existing.dtypes[0],count=1,
                                width=x1-x0,height=y1-y0,crs=ds.crs,transform=ds.window_transform(win),
                                nodata=ds.nodata,compress="deflate") as dst:
                            dst.write(existing.read(1,window=Window(b,a,x1-x0,y1-y0)),1)
                        os.replace(crop,target)
                        return target
        jobs = []
        for y in range(y0//th,(y1-1)//th+1):
            for x in range(x0//tw,(x1-1)//tw+1):
                idx = y*math.ceil(width/tw)+x
                begin,stop = offsets[idx],offsets[idx]+counts[idx]
                for start in range(begin,stop,512*1024):
                    jobs.append((start,min(stop,start+512*1024)-1))
        def fetch(job):
            return job[0],block(url,*job,etag)[0]
        total = sum(end-start+1 for start,end in jobs)
        done = 0
        with partial.open("r+b") as dst, ThreadPoolExecutor(5) as pool:
            for fut in as_completed([pool.submit(fetch,j) for j in jobs]):
                pos,data = fut.result()
                dst.seek(pos)
                dst.write(data)
                done += len(data)
                progress(0.98 * done / total)
        win = Window(x0,y0,x1-x0,y1-y0)
        crop = Path(tmp)/"crop.tif"
        with rasterio.open(partial) as ds, rasterio.open(crop,"w",driver="GTiff",dtype=ds.dtypes[0],count=1,
                width=x1-x0,height=y1-y0,crs=ds.crs,transform=ds.window_transform(win),nodata=ds.nodata,compress="deflate") as dst:
            dst.write(ds.read(1,window=win),1)
        os.replace(crop,target)
    return target
