"""Windowed reads of OpenLandMap v0.2 surface layers; no global file download."""
import math
import struct
import zlib
import hashlib
import os
import tempfile
import numpy as np
from rasterio.transform import from_origin
from services.pine_online import CACHE, get, bounds, warp, valid_grid


def ranged(url, start, end):
    cache = CACHE / "soil-ranges"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{url} {start} {end}".encode()).hexdigest()
    path = cache / key
    if path.is_file() and path.stat().st_size == end-start+1:
        return path.read_bytes()
    with get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True,
             params={"range": f"{start}-{end}"}) as resp:
        if resp.status_code != 206 or not resp.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise IOError("Soil host did not honor byte range: " + url)
        data = resp.content
    if len(data) != end-start+1:
        raise IOError("Incomplete soil download")
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    return data


def read_soil(profile, record, field, scale, progress=lambda f: None, *, validate=True):
    bbox = bounds(profile, "EPSG:4326")
    if bbox[2] < bbox[0]:
        from rasterio.windows import Window, transform
        # Warp both sides of the antimeridian independently onto the same target.
        boxes = [(bbox[0], bbox[1], 180, bbox[3]), (-180, bbox[1], bbox[2], bbox[3])]
        parts = [subset(profile, record, field, scale, box, lambda f: progress((i+f)/2))
                 for i,box in enumerate(boxes)]
        arr = np.where(np.isfinite(parts[0]), parts[0], parts[1])
    else:
        arr = subset(profile, record, field, scale, bbox, progress)
    return valid_grid(arr, field, 30) if validate else arr


def subset(profile, record, field, scale, bbox, progress):
    filename = 'sol_'+field+'_m_250m_b0..0cm_1950..2017_v0.2.tif'
    url = f'https://zenodo.org/records/{record}/files/{filename}'
    header=ranged(url,0,4095)
    progress(.02)
    if header[:8]!=bytes.fromhex('49492b0008000000'):raise ValueError('Expected little-endian BigTIFF')
    loc=struct.unpack_from('<Q',header,8)[0];k=struct.unpack_from('<Q',header,loc)[0]
    tags={a:(b,c,d) for a,b,c,d in (struct.unpack_from('<HHQQ',header,loc+8+20*i) for i in range(k))}
    width,height=tags[256][2],tags[257][2]
    if not (tags[258][2]==8 and tags[259][2]==8 and tags[278][2]==1 and tags[317][2]==1):raise ValueError('Not one-row DEFLATE byte strips')
    point=tags[33922][2];pixel=tags[33550][2];end=max(point+47,pixel+23)
    geo=ranged(url,min(point,pixel),end);base=min(point,pixel)
    progress(.05)
    sx,sy,_=struct.unpack_from('<ddd',geo,pixel-base);i,j,_,base_x,base_y,_=struct.unpack_from('<dddddd',geo,point-base)
    if i or j:raise ValueError('Unexpected georeference')
    nodata=int(tags[42113][2].to_bytes(8,'little').strip(b'\0'))
    x0=max(0,math.floor((bbox[0]-base_x)/sx)-2);x1=min(width,math.ceil((bbox[2]-base_x)/sx)+2)
    y0=max(0,math.floor((base_y-bbox[3])/sy)-2);y1=min(height,math.ceil((base_y-bbox[1])/sy)+2)
    def read_array(tag):
        typ,count,ptr=tags[tag]
        if typ!=16 or count!=height:raise ValueError('Unexpected strip offsets')
        return np.frombuffer(ranged(url,ptr+y0*8,ptr+y1*8-1),dtype='<u8').astype('int64')
    off=read_array(273);size=read_array(279);first,last=int(off.min()),int((off+size).max())-1
    if last-first>128000000:raise ValueError('Requested soil window too large')
    chunks=[(a,min(a+1048575,last)) for a in range(first,last+1,1048576)]
    progress(.1)
    payload=bytearray()
    for a,b in chunks:
        payload.extend(ranged(url,a,b))
        progress(.1+.85*len(payload)/(last-first+1))
    vals=[]
    for start,n in zip(off,size):
        band=np.frombuffer(zlib.decompress(payload[start-first:start-first+n]),dtype='uint8')
        if len(band)!=width:raise ValueError('Wrong row width')
        vals.append(band[x0:x1])
    subset=np.stack(vals);tr=from_origin(base_x+x0*sx,base_y-y0*sy,sx,sy)

    values = subset.astype("float32") * scale
    values[subset == nodata] = np.nan
    return warp(values, tr, "EPSG:4326", profile)
