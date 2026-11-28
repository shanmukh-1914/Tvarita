"""Dataset-driven evaluation helpers. Functions return measured metrics only."""
def classification_metrics(y_true,y_pred):
    from sklearn.metrics import accuracy_score,precision_recall_fscore_support
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,average="macro",zero_division=0)
    return {"accuracy":float(accuracy_score(y_true,y_pred)),"precision_macro":float(p),"recall_macro":float(r),"f1_macro":float(f)}
def recall_at_k(relevant,retrieved,k):
    if k<1: raise ValueError("k must be positive")
    relevant=set(relevant)
    return len(relevant & set(retrieved[:k]))/len(relevant) if relevant else 0.0
def mrr(relevant,retrieved):
    relevant=set(relevant)
    return next((1.0/i for i,item in enumerate(retrieved,1) if item in relevant),0.0)
def error_rates(reference,hypothesis):
    ref=list(reference); hyp=list(hypothesis)
    if not ref: raise ValueError("Reference text must be nonempty")
    previous=list(range(len(hyp)+1))
    for i,token in enumerate(ref,1):
        current=[i]
        for j,candidate in enumerate(hyp,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(token!=candidate)))
        previous=current
    errors=previous[-1]
    return errors/len(ref)
def wer(reference,hypothesis):
    return error_rates(reference.split(),hypothesis.split())
def cer(reference,hypothesis):
    return error_rates(reference,hypothesis)
def latency_memory(callable_,*args,**kwargs):
    import time,tracemalloc
    tracemalloc.start(); start=time.perf_counter()
    try: result=callable_(*args,**kwargs); elapsed=time.perf_counter()-start
    finally: _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return result,{"latency_seconds":elapsed,"peak_python_bytes":peak}
