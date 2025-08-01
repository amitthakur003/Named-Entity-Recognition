# Test script to verify setup and dataset loading
import os
import pandas as pd
from data_preprocessing import DataPreprocessor

def test_dataset_loading():
    """
    Test if the dataset can be loaded and processed correctly
    """
    print("="*60)
    print("TESTING DATASET LOADING")
    print("="*60)
    
    # Check if sample_data.csv exists
    if not os.path.exists('sample_data.csv'):
        print("sample_data.csv not found!")
        return False
    
    print("sample_data.csv found")
    
    # Try to load the dataset
    preprocessor = DataPreprocessor()
    
    try:
        df = preprocessor.load_csv_data('sample_data.csv')
        
        if df is not None:
            print(f" Dataset loaded successfully!")
            print(f"   - Rows: {len(df)}")
            print(f"   - Columns: {list(df.columns)}")
            
        
            prepared_df = preprocessor.prepare_training_data(df)
            print(f" Data preparation completed!")
            print(f"   - Prepared rows: {len(prepared_df)}")
            
           
            spacy_data = preprocessor.create_spacy_format(prepared_df)
            print(f" spaCy format conversion completed!")
            print(f"   - Training examples: {len(spacy_data)}")
            
          
            train_data, val_data, test_data = preprocessor.split_data(spacy_data)
            print(f" Data splitting completed!")
            print(f"   - Train: {len(train_data)}")
            print(f"   - Validation: {len(val_data)}")
            print(f"   - Test: {len(test_data)}")
            
            return True
        else:
            print(" Failed to load dataset")
            return False
            
    except Exception as e:
        print(f" Error during dataset processing: {e}")
        return False

def test_dependencies():
    """
    Test if all required dependencies are installed
    """
    print("\n" + "="*60)
    print("TESTING DEPENDENCIES")
    print("="*60)
    
    dependencies = [
        'pandas',
        'numpy',
        'sklearn',
        'spacy',
        'streamlit',
        'plotly'
    ]
    
    all_good = True
    for dep in dependencies:
        try:
            __import__(dep)
            print(f" {dep}")
        except ImportError:
            print(f" {dep} - NOT INSTALLED")
            all_good = False
    
    return all_good

def test_spacy_model():
    """
    Test if spaCy model can be loaded
    """
    print("\n" + "="*60)
    print("TESTING SPACY MODEL")
    print("="*60)
    
    try:
        import spacy
        nlp = spacy.blank('en')
        print("spaCy model loaded successfully")
        return True
    except Exception as e:
        print(f" spaCy model loading failed: {e}")
        print("   Run: python -m spacy download en_core_web_sm")
        return False

def main():
    """
    Run all tests
    """
    print(" RUNNING SETUP TESTS")
    print("="*60)
    
    # Test dependencies
    deps_ok = test_dependencies()
    
    # Test spaCy model
    spacy_ok = test_spacy_model()
    
   
    dataset_ok = test_dataset_loading()
    
    print("\n" + "="*60)
    print("TEST RESULTS SUMMARY")
    print("="*60)
    
    if deps_ok and spacy_ok and dataset_ok:
        print(" ALL TESTS PASSED!")
        print(" Your setup is ready for training")
        print("\nNext steps:")
        print("1. Run: python train_model.py")
        print("2. Choose 'y' when asked to use your CSV file")
        print("3. Select 'sample_data.csv'")
    else:
        print(" SOME TESTS FAILED")
        if not deps_ok:
            print("   - Install missing dependencies")
        if not spacy_ok:
            print("   - Download spaCy model")
        if not dataset_ok:
            print("   - Check your dataset format")
        
        print("\nFix the issues above, then run this test again.")

if __name__ == "__main__":
    main() 