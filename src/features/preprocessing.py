from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def create_preprocessor(numerical_cols, categorical_cols):

    

    numerical = Pipeline(steps = [
    ('num', StandardScaler())])

    categorical = Pipeline(steps = [
    ('enc', OneHotEncoder(drop = 'first', sparse_output = False, handle_unknown = 'ignore'))])

    preprocessed = ColumnTransformer(transformers = [
    ('no', numerical, numerical_cols),
    ('cat', categorical, categorical_cols)], 
    verbose_feature_names_out = False, remainder = 'passthrough')
    
    preprocessed.set_output(transform = 'pandas')


    
