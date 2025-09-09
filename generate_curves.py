"""
Author: Micah Painter
Date: 25 March 2024
Function: Generate learning curves for Random Forest and SVM for two different datasets 
"""

import optparse
import sys
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.datasets import fetch_20newsgroups_vectorized
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import validation_curve
from sklearn.svm import SVC
from sklearn import svm
from sklearn.model_selection import GridSearchCV
import sklearn.utils as utils
import numpy as np
import matplotlib.pyplot as plt

def main():
    '''
    main function for generate_curves. 
    takes in a dataset dictated by the command line and graphs a learning curve for hyperparameters.
    '''
    opts = parse_args()

    # if user inputs cancer dataset
    if opts.dataset == "cancer":
        data = load_breast_cancer()
        X = data['data']
        y = data['target']
    
    # if user input mnist dataset
    if opts.dataset == "mnist":
        data = fetch_openml('mnist_784',
        data_home='/home/mpainter/Public/cs360/sklearn-data')
        X = np.array(data['data'])
        y = np.array(data['target'])
        y = np.array([int(i) for i in y])
        X,y = utils.shuffle(X,y)
        X = X[:1000]
        y = y[:1000]
        X = X/255

    # if user inputs news dataset
    if opts.dataset == 'news':
        data = fetch_20newsgroups_vectorized(subset='all', 
        data_home="/home/smathieson/Public/cs360/sklearn-data/", as_frame=True)
        X = np.array(data['data'])
        y = np.array(data['target'])
        y = np.array([int(i) for i in y])
        X,y = utils.shuffle(X,y)
        X = X[:100]
        y = y[:100]

    #SUPPORT VECTOR MACHINE:
    svm_params = np.logspace(-5, 1, 7)
    print(X)
    print(y)
    print(svm_params)
    svm = SVC(kernel='rbf')
    param_name, param_range = "gamma", svm_params
    train_scores_svm, test_scores_svm = validation_curve(svm, X, y, param_name=param_name, param_range=param_range, cv=3)
    train_new_svm = []
    test_new_svm = []
    for i in range(len(svm_params)):
        # find means
        average_train_svm = train_scores_svm[i].mean()
        average_test_svm = test_scores_svm[i].mean()

        # put means in new list
        train_new_svm = train_new_svm + [average_train_svm]
        test_new_svm = test_new_svm + [average_test_svm]

        # print out the averages
        print(svm_params[i], " ", average_train_svm, " ", average_test_svm)

    #RANDOM FORESTS:
    rfc_params = [1 + i * 10 for i in range(21)]
    rfc = RandomForestClassifier()
    param_name_rfc, param_range_rfc = "n_estimators", rfc_params
    train_scores_rfc, test_scores_rfc = validation_curve(rfc, X, y, param_name=param_name_rfc, param_range=param_range_rfc, cv=3)
    train_new_rfc = []
    test_new_rfc = []
    for i in range(len(rfc_params)):
        average_train_rfc = train_scores_rfc[i].mean()
        average_test_rfc = test_scores_rfc[i].mean()
        
        # put means in new list
        train_new_rfc = train_new_rfc + [average_train_rfc]
        test_new_rfc = test_new_rfc + [average_test_rfc]

        print(rfc_params[i], " ", average_train_rfc, " ", average_test_rfc)

    #GRAPH
    print("params", svm_params)
    print("average", train_new_svm)

    # Plot the rfc graph
    title = "rfc learning curve for "+opts.dataset
    plt.title(title)
    plt.xlabel("number of trees")
    plt.ylabel("accuracy")
    plt.plot(rfc_params, train_new_rfc, label="training data")
    plt.plot(rfc_params, test_new_rfc, label="testing data")
    plt.legend()
    save_fig = "rfc_"+opts.dataset
    plt.savefig("figs/"+save_fig+'.png')
    plt.show()

    # Plot the svm graph
    title = "svm learning curve for "+opts.dataset
    plt.title(title)
    plt.xlabel("gamma")
    plt.ylabel("accuracy")
    plt.xscale("log") # change x axis to log scale
    plt.plot(svm_params, train_new_svm, label='training data')
    plt.plot(svm_params, test_new_svm, label='testing data') 
    plt.legend()
    save_fig = "svm_"+opts.dataset
    plt.savefig("figs/"+save_fig+'.png')
    plt.show()
    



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