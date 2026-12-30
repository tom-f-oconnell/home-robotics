import sys, numpy as np
from multiprocessing import Pool
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
def f(p):
    try:
        with np.load(p) as d: t=d['tris']; c=d['cloth']
    except Exception as e: return p,None,str(e)[:60]
    a,b=c[0],c[-1]; n=len(a); e=np.r_[t[:,:2],t[:,1:]]
    _,l=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)),directed=False)
    s=np.bincount(l); big=np.argmax(s); g=l==big; w=[]
    # how far each other piece's vertices are from the main piece, start and end
    for i in np.where(s>50)[0]:
        if i==big: continue
        m=l==i; w.append((float(cKDTree(b[g]).query(b[m])[0].max()*1000),float(cKDTree(a[g]).query(a[m])[0].max()*1000),int(s[i])))
    return p,(max(w) if w else (0,0,0)),len(w)+1
if __name__=='__main__':
    with Pool(8) as P:
        for p,w,k in P.imap(f,sys.argv[1:]):
            q='/'.join(p.split('/')[-3:])
            print(q, 'pieces',k,'ERR' if w is None else 'end %.0f start %.0f mm (%d)'%w, '<<APART' if w and w[0]>50 else '', flush=True)
