Welcome to the Confusion-Matirx wiki!

# Machine Learning Model and getting the confusion matrix
    #
    import numpy as np 
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    def generate_synthetic_data():
         #generate synthetic classification data with 1000 samples and 20 features
         X, y = make_classification(n_samples=1000, n_features =20, random_state=42)
         return X, y

    def split_data(X,y):
    # Split data into training and testing by 100-20 split
        X_train, X_test, y_train, y_test = train_test_split(X,y, test_size = 0.2, random_state=42)
        return X_train, X_test, y_train, y_test

    def train_random_forest(X_train, y_train):
        #Initialize the random forrest classifier with 100 trees
        clf=RandomForestClassifier(n_estimators=100, random_state=42)
    
        #train the classifier
        clf.fit(X_train, y_train)
        return clf


        def evaluate_model(clf,X_test,y_test):
        #Make prediction of the test set
        y_pred = clf.predict(X_test)

        #calculate the accuracy of the model
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy: .2f}")

        #Display Classification Report
        print("Classification Report")
        print(classification_report(y_test,y_pred))

        #Display confusion matrix
        print("Confusion Matirx")
        print(confusion_matrix(y_test, y_pred))

    #Main function to execute the work flow
    def main():
        #Generate synthetic data
        X, y = generate_synthetic_data()

        #Split the data to training and testing data
        X_train, X_test, y_train, y_test = split_data(X,y)

        #train random forest classifier
        clf = train_random_forest(X_train, y_train)

        #Evaluate the model at testset
        evaluate_model(clf, X_test, y_test)

    ###Execute the manin function 
    if __name__ == "__main__":
        main()

<img width="1021" alt="Screen Shot 2024-01-13 at 9 50 08 PM" src="https://github.com/mousavibehnam85/Confusion-Matirx/assets/154640858/f3fd9cca-d41a-4a35-b4b7-0cdd59accc82">
