import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
import os
from src.logger import get_logger
from src.custom_exception import CustomException


logger = get_logger(__name__)


class DataProcessing:
    def __init__(self,file_path):
        self.file_path=file_path
        self.df = None
        self.processed_data_path = "artifacts/processed"
        os.makedirs(self.processed_data_path,exist_ok=True)
    def load_data(self):
        try:
            self.df = pd.read_csv(self.file_path)
            logger.info("Read the data successfully....")
        except Exception as e:
            logger.error(f"Eror while reading data {e}")
            raise CustomException("Failes to read data ",e)
    def handle_outliers(self,column):
        try:
            logger.info("Starting Handleoutlier Operation")
            q1 = self.df[column].quantile(0.25)
            q3 = self.df[column].quantile(0.75)

            iqr = q3-q1
            Lower_value = q1-1.5*iqr
            Upper_value = q3+1.5*iqr
            sepal_median = np.median(self.df[column])

            for i in self.df[column]:
                if i>Upper_value or i<Lower_value:
                    self.df[column]= self.df[column].replace(i,sepal_median)

            logger.info("Handled Outliers Successfully....")
        except Exception as e:
            logger.error(f"Eror while handling outliers {e}")
            raise CustomException("Failes to handle outliers ",e)
        

    def split_data(self):
        try:
            x = self.df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
            y = self.df["Species"]
            xtrain,xtest,ytrain,ytest= train_test_split(x,y,test_size=0.2,random_state=42)
            logger.info("Data Splitted Succesfully.....")

            joblib.dump(xtrain,os.path.join(self.processed_data_path,"xtrain.pkl"))
            joblib.dump(xtest,os.path.join(self.processed_data_path,"xtest.pkl"))
            joblib.dump(ytrain,os.path.join(self.processed_data_path,"ytrain.pkl"))
            joblib.dump(ytest,os.path.join(self.processed_data_path,"ytest.pkl"))

            logger.info("Files saved successfully for data processing step....")
        except Exception as e:
            logger.error(f"Eror while splitting data {e}")
            raise CustomException("Failed to split data ",e)
    
    def run(self):
        self.load_data()
        self.handle_outliers('SepalWidthCm')
        self.split_data()
if __name__ == "__main__":
    data_processor = DataProcessing(r"C:\Users\vigna\Desktop\MLOPS\Course1\MLOPS-Minor1\artifacts\raw\data.csv")
    data_processor.run()
    

            


    