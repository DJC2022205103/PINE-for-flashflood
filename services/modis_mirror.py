"""Read the same Terra LAI composite from the Planetary Computer COG mirror."""
from contextlib import ExitStack
from datetime import datetime
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
import os
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds

from services.pine_online import CACHE, SINUS, get


def subset(day, west, south, east, north):
    collection = "modis-15A2H-061"
    date = datetime.strptime(day,"A%Y%j").strftime("%Y-%m-%d")
    api = "https://planetarycomputer.microsoft.com/api"
    # Include context for interpolating shoreline and urban pixels.
    region = (west-3500,south-3500,east+3500,north+3500)
    l,b,r,t = transform_bounds(SINUS,"EPSG:4326",*region,densify_pts=31)
    boxes = [(l,b,r,t)] if l <= r else [(l,b,180,t),(-180,b,r,t)]
    items = {}
    for box in boxes:
        with get(api+"/stac/v1/search",params=dict(collections=collection,limit=100,
                 bbox=",".join(map(str,box)),datetime=f"{date}T00:00:00Z/{date}T23:59:59Z")) as response:
            response.raise_for_status()
            for item in response.json()["features"]:
                if item["id"].startswith("MOD15A2H."+day+".") and item["properties"]["platform"]=="terra":
                    items[item["id"]] = item["assets"]["Lai_500m"]
    if not items:
        raise ValueError(f"No Terra MOD15A2H LAI coverage for {day}")
    folder = CACHE/"modis-terra"
    folder.mkdir(exist_ok=True,parents=True)
    token = None
    with ExitStack() as stack:
        sources = []
        for asset in items.values():
            href = urlsplit(asset["href"])
            if href.scheme!="https" or href.hostname!="modiseuwest.blob.core.windows.net" or not href.path.startswith("/modis-061-cogs/MOD15A2H/"):
                raise ValueError("Unexpected MODIS mirror asset")
            if asset["raster:bands"][0]["scale"] != 0.1:
                raise ValueError("Unexpected MODIS LAI scale")
            name = href.path.rsplit("/",1)[1]
            target = folder/name
            if not target.is_file():
                if token is None:
                    with get(api+"/sas/v1/token/modiseuwest/modis-061-cogs") as resp:
                        resp.raise_for_status()
                        token = resp.json()["token"]
                with TemporaryDirectory(dir=folder) as tmp:
                    temp = Path(tmp)/name
                    try:
                        with get(asset["href"]+"?"+token,stream=True) as resp, temp.open("wb") as out:
                            resp.raise_for_status()
                            for chunk in resp.iter_content(256*1024):
                                out.write(chunk)
                                if out.tell()>32*1024**2:
                                    raise ValueError("Oversize MODIS tile")
                    except OSError as exc:
                        raise OSError(f"MODIS mirror download failed: {name} ({type(exc).__name__})") from None
                    with rasterio.open(temp) as ds:
                        if ds.count!=1 or ds.dtypes[0]!="uint8" or ds.width!=2400 or not 460<ds.res[0]<470:
                            raise ValueError("Invalid MODIS LAI tile")
                        ds.read(1)  # Reject truncated downloads before caching.
                    os.replace(temp,target)
            sources.append(stack.enter_context(rasterio.open(target)))
        tr = sources[0].transform
        x0,y0 = ~tr*(region[0],region[3])
        x1,y1 = ~tr*(region[2],region[1])
        left,top = tr*(floor(x0),floor(y0))
        right,bottom = tr*(ceil(x1),ceil(y1))
        data,tr = merge(sources,bounds=(left,bottom,right,top),nodata=255)
        return dict(nrows=data.shape[1],ncols=data.shape[2],subset=[dict(data=data[0])],
                    cellsize=tr.a,xllcorner=tr.c,yllcorner=tr.f+tr.e*data.shape[1],scale=0.1)
