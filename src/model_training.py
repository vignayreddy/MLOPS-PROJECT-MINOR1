import joblib
import os
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix,precision_score,recall_score,f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from src.logger import get_logger 
from src.custom_exception import CustomException

logger = get_logger(__name__)

class ModelTraining:
    def __init__(self):
        self.processed_data_path = "artifacts/processed"
        self.model_path = "artifacts/models"
        os.makedirs(self.model_path,exist_ok=True)
        self.model=DecisionTreeClassifier(criterion="gini",max_depth=30,random_state=42)
        logger.info("Model Training Initialized....")

    def load_data(self):
        try:
            xtrain = joblib.load(os.path.join(self.processed_data_path,"xtrain.pkl"))
            xtest = joblib.load(os.path.join(self.processed_data_path,"xtest.pkl"))
            ytrain = joblib.load(os.path.join(self.processed_data_path,"ytrain.pkl"))
            ytest = joblib.load(os.path.join(self.processed_data_path,"ytest.pkl"))
            
            logger.info("Data Loaded Successfully....")
            return xtrain,xtest,ytrain,ytest
        except Exception as e:
            logger.error(f"Error while loading the data {e} ")
            raise CustomException("Error while loading data ",e)
    def train_model(self,xtrain,ytrain):
        try:
            self.model.fit(xtrain,ytrain)
            joblib.dump(self.model,os.path.join(self.model_path,"model.pkl"))
            logger.info("Model Trained and saved Successfully...")
        except Exception as e:
            logger.error(f"Error while model training {e} ")
            raise CustomException("Error while model training ",e)
        
    def evaluate_model(self,xtest,ytest):
        try:
            ypred = self.model.predict(xtest)

            accuracy = accuracy_score(ytest,ypred)
            precision = precision_score(ytest,ypred,average="weighted")
            recall = recall_score(ytest,ypred,average="weighted")
            f1 = f1_score(ytest,ypred,average="weighted")

            logger.info(f"Accuracy Score : {accuracy} ")
            logger.info(f"Precision Score : {precision}")
            logger.info(f"Recall Score {recall} ")
            logger.info(f"F1_Score : {f1} ")

            cm = confusion_matrix(ytest,ypred)
            plt.figure(figsize=(8,6))
            sns.heatmap(cm,annot=True,cmap="Blues",xticklabels=np.unique(ytest),yticklabels=np.unique(ytest))
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted Labels")
            plt.ylabel("Actual Labels")
           
            confusion_matrix_path = os.path.join(self.model_path,"confusion_matrix.png")
            plt.savefig(confusion_matrix_path)
            plt.show()
            plt.close()

            logger.info("Confusion Matrix saved successfully...")

        except Exception as e:
            logger.error(f"Error while model evaluation {e} ")
            raise CustomException("Error while model evauation ",e)
        
    def run(self):
        xtrain,xtest,ytrain,ytest = self.load_data()
        self.train_model(xtrain,ytrain)
        self.evaluate_model(xtest,ytest)

if __name__=="__main__":
    trainer = ModelTraining()
    trainer.run()


