import pickle,collections
D=pickle.load(open('rows2.pkl','rb'))
base=lambda x:x[0]>.015 and (x[1]>2 and x[2]<.2 or x[1]>3 and x[2]<.5 or x[1]>20 and x[2]<.85)
for n,f in {'before':base,**{f'and changed>{q}':(lambda x,q=q:base(x) and x[4]>q) for q in (.4,.5,.6,.65)}}.items():
    hit=tot=0; e=collections.Counter()
    for k,_,R in D:
        got={i+1 for i,x in enumerate(R) if x[0]>.32 or f(x)}
        if k=='splice': true=set(range(20,len(R)+1,20)); hit+=len(got&true); tot+=len(true)
        else: e[k]+=len({g for g in got if R[g-1][0]<=.32 and g>1})
    print(f'{n:16s} {hit}/{tot}',dict(e))
