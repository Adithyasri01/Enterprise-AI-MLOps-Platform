import hashlib, json, pathlib, requests

def download(url, path):
    path=pathlib.Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s=requests.Session(); s.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
        tmp=path.with_suffix(path.suffix+'.part')
        with s.get(url,stream=True,timeout=(20,120)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
        tmp.replace(path)
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return {'url':url,'file':str(path),'sha256':h.hexdigest(),'bytes':path.stat().st_size}

if __name__=='__main__':
    import sys
    if len(sys.argv)!=2: raise SystemExit('Supply path to creditcard.csv downloaded from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud')
    import shutil
    src=pathlib.Path(sys.argv[1]); dest=pathlib.Path('data/creditcard.csv');dest.parent.mkdir(exist_ok=True);shutil.copyfile(src,dest)
    print('Saved',dest)
