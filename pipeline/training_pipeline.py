from src.data_processing import DataProcessing
from src.model_training import ModelTraining




if __name__ == "__main__":
    data_processor = DataProcessing(r"C:\Users\vigna\Desktop\MLOPS\Course1\MLOPS-Minor1\artifacts\raw\data.csv")
    data_processor.run()
    trainer = ModelTraining()
    trainer.run()