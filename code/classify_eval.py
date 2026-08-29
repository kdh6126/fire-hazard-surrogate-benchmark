# -*- coding: utf-8 -*-
"""분류 정식 평가 — 반복 층화 K-fold CV + 클래스별 P/R/F1 + macro-F1 mean±std + 불균형 대조."""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
sys.path.insert(0,"code")
from train_real_gt_classifier import load
OUT=Path("validation"); OUT.mkdir(exist_ok=True)

def evalh(hazard, ddir, weighted=True):
    X,y,cols=load(hazard, Path(ddir))
    classes=sorted(set(y)); cw="balanced" if weighted else None
    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    accs=[]; mf1s=[]; per=[]
    CM=np.zeros((len(classes),len(classes)),int)
    for tr,te in cv.split(X,y):
        clf=RandomForestClassifier(n_estimators=300,max_depth=12,random_state=0,class_weight=cw)
        clf.fit(X[tr],y[tr]); p=clf.predict(X[te])
        accs.append(accuracy_score(y[te],p)); mf1s.append(f1_score(y[te],p,average="macro"))
        pr,rc,f1,su=precision_recall_fscore_support(y[te],p,labels=classes,zero_division=0)
        per.append(np.stack([pr,rc,f1]))
        CM+=confusion_matrix(y[te],p,labels=classes)
    per=np.mean(per,0)  # (3metric, nclass)
    from collections import Counter
    dist=Counter(y.tolist())
    return {"hazard":hazard,"n":len(y),"classes":[int(c) for c in classes],"class_dist":{int(k):int(v) for k,v in sorted(dist.items())},
            "weighted":weighted,
            "accuracy":f"{np.mean(accs):.3f}±{np.std(accs):.3f}","macro_f1":f"{np.mean(mf1s):.3f}±{np.std(mf1s):.3f}",
            "acc_mean":round(float(np.mean(accs)),4),"macrof1_mean":round(float(np.mean(mf1s)),4),"macrof1_std":round(float(np.std(mf1s)),4),
            "per_class":{int(c):{"precision":round(float(per[0,i]),3),"recall":round(float(per[1,i]),3),"f1":round(float(per[2,i]),3)} for i,c in enumerate(classes)},
            "confusion":CM.tolist()}

def evalh_smote(hazard, ddir):
    try: from imblearn.over_sampling import SMOTE; use_smote=True
    except Exception: use_smote=False
    from collections import Counter
    X,y,cols=load(hazard, Path(ddir)); classes=sorted(set(y))
    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=0); accs=[];mf=[]; per=[]
    CM=np.zeros((len(classes),len(classes)),int)
    for tr,te in cv.split(X,y):
        Xt,yt=X[tr],y[tr]
        if use_smote:
            try:
                mn=min(Counter(yt).values())
                Xt,yt=SMOTE(random_state=0,k_neighbors=min(5,mn-1) if mn>1 else 1).fit_resample(Xt,yt)
            except Exception: pass
        clf=RandomForestClassifier(n_estimators=300,max_depth=12,random_state=0)
        clf.fit(Xt,yt); p=clf.predict(X[te])
        accs.append(accuracy_score(y[te],p)); mf.append(f1_score(y[te],p,average="macro"))
        pr,rc,f1,su=precision_recall_fscore_support(y[te],p,labels=classes,zero_division=0)
        per.append(np.stack([pr,rc,f1])); CM+=confusion_matrix(y[te],p,labels=classes)
    per=np.mean(per,0)
    return {"method":"SMOTE" if use_smote else "oversample_unavail",
            "accuracy":f"{np.mean(accs):.3f}±{np.std(accs):.3f}","macro_f1":f"{np.mean(mf):.3f}±{np.std(mf):.3f}",
            "macrof1_mean":round(float(np.mean(mf)),4),"macrof1_std":round(float(np.std(mf)),4),
            "per_class":{int(c):{"precision":round(float(per[0,i]),3),"recall":round(float(per[1,i]),3),"f1":round(float(per[2,i]),3)} for i,c in enumerate(classes)},
            "confusion":CM.tolist()}

def main():
    res={}
    for hz,dd in [("fire","datasets/real_fire_1000"),("flood","datasets/real_flood_1000")]:
        if not Path(dd,"scenarios.json").exists(): continue
        rb=evalh(hz,dd,True); ru=evalh(hz,dd,False)
        rs=evalh_smote(hz,dd); res[hz]={"balanced":rb,"unbalanced":ru,"smote":rs}
        print(f"\n=== {hz.upper()} (n={rb['n']}) 5x5 CV ===")
        print(f"  balanced:   acc {rb['accuracy']}  macro-F1 {rb['macro_f1']}")
        print(f"  unbalanced: acc {ru['accuracy']}  macro-F1 {ru['macro_f1']}")
        print(f"  SMOTE:      macro-F1 {rs['macro_f1']} ({rs['method']})")
        print(f"  클래스분포 {rb['class_dist']}")
        print("  [balanced 클래스별]")
        for c,m in rb["per_class"].items(): print(f"    class {c}: P {m['precision']} R {m['recall']} F1 {m['f1']}")
        print("  [SMOTE 클래스별]")
        for c,m in rs["per_class"].items(): print(f"    class {c}: P {m['precision']} R {m['recall']} F1 {m['f1']}")
    json.dump(res,open(OUT/"classify_cv.json","w"),ensure_ascii=False,indent=2)
    print("\nsaved validation/classify_cv.json")
if __name__=="__main__": main()
