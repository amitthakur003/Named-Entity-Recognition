# This script handles data loading, preprocessing, and model training and made by Amit Thakur
import os
import sys
import pandas as pd
from data_preprocessing import DataPreprocessor
from ner_model import NERModel
import json

def main():
    """
    Main training function
    """
    print("=" * 60)
    print("Named Entity Recognition (NER) Model Training")
    print("=" * 60)
    
   
    preprocessor = DataPreprocessor()
    ner_model = NERModel()
    
    csv_file = None
    use_sample_data = True
    
  
    csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
    
    if csv_files:
        print(f"\nFound CSV files: {csv_files}")
        choice = input("Do you want to use your own CSV file? (y/n): ").lower()
        
        if choice == 'y':
            if len(csv_files) == 1:
                csv_file = csv_files[0]
                use_sample_data = False
            else:
                print("Multiple CSV files found. Please choose one:")
                for i, file in enumerate(csv_files):
                    print(f"{i+1}. {file}")
                try:
                    choice = int(input("Enter number: ")) - 1
                    csv_file = csv_files[choice]
                    use_sample_data = False
                except:
                    print("Invalid choice. Using sample data.")
    
    # Load or create training data
    if use_sample_data:
        print("\nUsing sample training data...")
        df = preprocessor.create_sample_data(200)  # Create 200 sample articles which will help krega if files nahi h to
    else:
        print(f"\nLoading data from {csv_file}...")
        df = preprocessor.load_csv_data(csv_file)
        
        if df is None:
            print("Error loading CSV file. Using sample data instead.")
            df = preprocessor.create_sample_data(200) # Here sample data use ho jayega
            use_sample_data = True
    
   
    print("\nPreprocessing data...")
    prepared_df = preprocessor.prepare_training_data(df)
    
    
    print("Converting to training format...")
    spacy_data = preprocessor.create_spacy_format(prepared_df)
    
  
    print("Splitting data into train/validation/test sets...")
    train_data, val_data, test_data = preprocessor.split_data(spacy_data)
    
    print(f"Data split complete:")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Validation samples: {len(val_data)}")
    print(f"  Test samples: {len(test_data)}")
    
    
    training_examples = ner_model.create_training_examples(train_data)
    validation_examples = ner_model.create_training_examples(val_data)
    
    
    epochs = 30
    print(f"\nTraining for {epochs} epochs...")
    
    # Train the model
    ner_model.train_model(training_examples, validation_examples, epochs=epochs)
    
   
    print("\nEvaluating model on test data...")
    test_examples = ner_model.create_training_examples(test_data)
    evaluation_results = ner_model.evaluate_model(test_examples)
    
  
    print("\nSaving trained model...")
    ner_model.save_model()
    
   
    print("\nTesting model with sample texts...")
    test_texts = [
        "Apple CEO Tim Cook visited San Francisco for a technology conference.",
        "Microsoft's Bill Gates spoke at the annual meeting in New York City.",
        "Google's Sundar Pichai announced new features at the headquarters.",
        "Tesla CEO Elon Musk tweeted about the company's new factory in Austin, Texas.",
        "Amazon founder Jeff Bezos discussed e-commerce trends in Seattle, Washington."
    ]
    
    results = ner_model.test_model(test_texts)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    
    print("\nSample Predictions:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Text: {result['text']}")
        if result['entities']:
            print("   Entities found:")
            for entity in result['entities']:
                print(f"     - {entity['text']} ({entity['label']})")
        else:
            print("   No entities detected")
    
    print(f"\nModel saved to: {ner_model.trained_model_path}")
    print("\nYou can now use the model with the test_interface.py script!")

if __name__ == "__main__":
    main() 