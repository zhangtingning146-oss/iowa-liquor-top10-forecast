"""One matched CatBoost CPU/GPU benchmark on the same archived fold."""
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from .cross_category_data import CACHE,read_parquet
from .cross_category_models import LEAN,features,matrix,training
from .cross_category_screen import save
from .system_study_models import model_for


def run():
    pending=CACHE/"panel_1031100.parquet"
    p=read_parquet(pending)
    m="2025-12"
    tr=training(p,m,24)
    te=p[p.month.eq(m)]
    g=features(p)
    cols=sum((g[f"g{i}"] for i in range(1,5)),[])+list(LEAN)
    x,z=matrix(tr,te,cols,"cat_reg")
    output=[]
    cpu=None
    for device in ("CPU","GPU"):
        start=perf_counter()
        try:
            model=model_for("cat_reg").set_params(task_type=device,thread_count=2)
            model.fit(x,tr.actual_qty)
            fit=perf_counter()-start
            prediction=model.predict(z)
            if device=="CPU":
                cpu=prediction
            output.append(dict(code="1031100",month=m,device=device,status="ok",fit_seconds=fit,
                  train_rows=len(tr),features=x.shape[1],mae=np.abs(prediction-te.actual_qty).mean(),
                  average_diff_vs_cpu=np.abs(prediction-cpu).mean() if cpu is not None else np.nan))
        except Exception as err:
            if device=="CPU":
                raise
            output.append(dict(code="1031100",month=m,device=device,status=str(err),fit_seconds=np.nan,
                  elapsed_before_error=perf_counter()-start,train_rows=len(tr),features=x.shape[1]))
    save(output,"cpu_gpu_benchmark")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
