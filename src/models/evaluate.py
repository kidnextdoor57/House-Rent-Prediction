from path import path
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error



x_train, x_test, y_train, y_test = train_test_split(x, y, stratify = y > cut, random_state = 43, test_size = 0.2)
