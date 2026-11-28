"""Optional traditional ML pipelines with explicit schemas and held-out evaluation."""
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True)
class DatasetSchema:
    target: str
    features: tuple[str,...]
    task: str
    identifier: str|None=None

SCHEMAS={
"demand":DatasetSchema("demand",("date","location","workshop_type","lead_time","season"),"regression"),
"income":DatasetSchema("income",("date","order_count","average_price","workshop_income"),"regression","artisan_id"),
"audience":DatasetSchema("segment",("age_group","location","interests","visit_count"),"clustering"),
"feedback":DatasetSchema("label",("text","language"),"classification"),
"engagement":DatasetSchema("engagement",("content_type","language","audience","publish_hour"),"regression"),
"transactions":DatasetSchema("anomaly",("amount","timestamp","transaction_type","artisan_id"),"anomaly"),
}
@dataclass
class TrainedModel:
    kind:str
    model:object
    feature_columns:tuple[str,...]
    target_column:str
    metrics:dict

def _frame(dataset):
    import pandas as pd
    frame=dataset.copy() if isinstance(dataset,pd.DataFrame) else pd.read_csv(dataset)
    if frame.empty: raise ValueError("Dataset is empty")
    return frame

def train_demand_model(dataset,*,target="demand",features=None,test_size=.2,random_state=42):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
    frame=_frame(dataset); features=list(features or [c for c in frame.columns if c!=target])
    if target not in frame or not features: raise ValueError("Dataset must include demand target and at least one feature")
    X=frame[features]; y=frame[target]
    numeric=list(X.select_dtypes(include="number").columns); categorical=[c for c in features if c not in numeric]
    prep=ColumnTransformer([("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric),
      ("categorical",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),categorical)])
    x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=random_state)
    model=make_pipeline(prep,RandomForestRegressor(n_estimators=200,random_state=random_state,n_jobs=-1))
    model.fit(x_train,y_train); pred=model.predict(x_test)
    metrics={"mae":float(mean_absolute_error(y_test,pred)),"rmse":float(mean_squared_error(y_test,pred)**.5),"r2":float(r2_score(y_test,pred)),"test_rows":len(y_test)}
    return TrainedModel("demand",model,tuple(features),target,metrics)

def predict_demand(model,features):
    import pandas as pd
    if model.kind!="demand": raise ValueError("Expected a demand model")
    frame=features if isinstance(features,pd.DataFrame) else pd.DataFrame([features])
    missing=set(model.feature_columns)-set(frame.columns)
    if missing: raise ValueError(f"Missing prediction features: {sorted(missing)}")
    return model.model.predict(frame[list(model.feature_columns)])

def analyze_feedback(feedback_records,*,text_column="text",label_column="label",model=None):
    if model is None: raise ValueError("Feedback classification requires a model trained on supplied labeled feedback")
    frame=_frame(feedback_records)
    if text_column not in frame: raise ValueError(f"Missing feedback column {text_column!r}")
    if label_column in frame and hasattr(model,"fit"):
        model.fit(frame[text_column].fillna("").astype(str),frame[label_column])
        return {"model":model,"predictions":model.predict(frame[text_column].fillna("").astype(str)),"trained_rows":len(frame)}
    return model.predict(frame[text_column].fillna("").astype(str))
