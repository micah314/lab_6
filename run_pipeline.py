"""
Author: Micah Painter
Date: 25 March 2024
Function: Compare Random Forest and SVM generalization error using two datasets. 
"""
import optparse
import sys
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.datasets import fetch_20newsgroups_vectorized
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn import svm
from sklearn.model_selection import GridSearchCV
import sklearn.utils as utils
import numpy as np

def main():
    """
    This is the main function for the run_pipeline file. 
    Takes in data from a dataset based on the user input.
    Calls run_tune_test to find random forest classifier and SVM
    """
    opts = parse_args()

    # get the data if we're using the cancer dataset
    if opts.dataset == "cancer":
        data = load_breast_cancer()
        X = data['data']
        y = data['target']
    
    # get the data if we're using the mnist dataset
    if opts.dataset == "mnist":
        data = fetch_openml('mnist_784', # fetch the data
        data_home='/home/mpainter/Public/cs360/sklearn-data')
        X = np.array(data['data'])
        y = np.array(data['target'])

        # take a random 1000 points and normalize
        X,y = utils.shuffle(X,y) 
        X = X[:1000]
        y = y[:1000]
        y = np.array([int(i) for i in y])
        X = X/255

    # get the data if we're using the news dataset
    if opts.dataset == 'news':
        data = fetch_20newsgroups_vectorized(subset='all', 
        data_home="/home/smathieson/Public/cs360/sklearn-data/", as_frame=True)
        X = np.array(data['data'])
        y = np.array(data['target'])
        print("X", X.shape)
        print("y", y.shape)

        # take a random 100 points (because of time constraints)
        X,y = utils.shuffle(X,y)
        X = X[:100]
        y = y[:100]
        y = np.array([int(i) for i in y])

    print("X", X)
    print(y)
    print(X.shape)
    print(y.shape)

    # RANDOM FOREST CLASSIFIER 
    print("RFC")
    rfc_clf = RandomForestClassifier(n_estimators=200)
    print("gets here 1")
    rfc_params = {'max_features':[0.01, 0.1, 0.5, 1, "sqrt"]}
    rfc_results = run_tune_test(rfc_clf, rfc_params, X, y)
    print("gets here 2")

    #SUPPORT VECTOR MACHINE
    print("SVM")
    svm_clf = SVC(kernel='rbf')
    print("gets here 3")
    svm_params = {'C':[1, 10, 100, 1000], "gamma":[10**-4, 10**-3, 10**-2, 10**-1, 1]}
    svm_results = run_tune_test(svm_clf, svm_params, X, y)
    print("gets here 4")

def run_tune_test(learner, params, X, y):
    """
    Takes in a base learner (Random Forest or SVM), a list of parameters to iterate over, and X and y data
    Does not return anything.
    Prints the training and testing accuracies. 
    """
    test_accuracy = []

    # StratifiedKFold based on example in documentation
    # Training and testing data for five different folds
    skf = StratifiedKFold(n_splits=5, random_state=42, shuffle=True)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print("fold", i, ":")

        # Use GridSearchCV to find the training and testing X and y data given our learner and parameters
        clf = GridSearchCV(learner, params)
        training_X = [X[i] for i in train_index]
        testing_X = [X[i] for i in test_index]
        training_y = [y[i] for i in train_index]
        testing_y = [y[i] for i in test_index]

        # fit the data to the model
        clf.fit(training_X, training_y)

        # format to print the parameters and the training accuracy score
        print(clf.best_params_)
        print("training score", i, ": ", clf.score(training_X, training_y))
        test_accuracy = test_accuracy + [clf.score(testing_X, testing_y)]

    # print the test accuracy score
    print("\nFold, Test Accuracy")
    for i in range(len(test_accuracy)):
        print(i + 1, " ", test_accuracy[i])
    print()

def parse_args():
    """Parse command line arguments (train and test arff files)."""
    parser = optparse.OptionParser(description='run decision tree method')

    parser.add_option('-d', '--dataset', type='string', help='path to' +\
        ' train arff file')

    (opts, args) = parser.parse_args()

    mandatories = ['dataset']
    for m in mandatories:
        if not opts.__dict__[m]:
            print('mandatory option ' + m + ' is missing\n')
            parser.print_help()
            sys.exit()

    return opts

main()