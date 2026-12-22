import requests, re, sys
base="https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
def ls(prefix, delim="/"):
    out=[];marker=""
    while True:
        r=requests.get(base,params=dict(delimiter=delim,prefix=prefix,marker=marker) if delim else dict(prefix=prefix,marker=marker),timeout=30)
        r.raise_for_status(); t=r.text
        p=re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>",t); k=re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>",t,re.S)
        out+= p+[f"{a} {b}" for a,b in k]
        if "<IsTruncated>true</IsTruncated>" not in t: break
        m=re.findall(r"<NextMarker>(.*?)</NextMarker>",t); marker=m[0] if m else (k[-1][0] if k else p[-1])
    return out
if __name__=="__main__":
    for p in sys.argv[1:]:
        r=ls(p); print(p,len(r)); print("\n".join(r[:12])); print("..."); print("\n".join(r[-4:]))
