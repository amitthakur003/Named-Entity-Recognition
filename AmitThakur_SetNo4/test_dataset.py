# Test script to check dataset loading with a smaller sample

import pandas as pd
import os

def test_dataset_sample():
    """
    Test loading a small sample of the dataset
    """
    print("="*60)
    print("TESTING DATASET SAMPLE")
    print("="*60)
    
    if not os.path.exists('sample_data.csv'):
        print("sample_data.csv not found!")
        return False
    
    try:
        
        print("Loading first 1000 rows for testing...")
        df = pd.read_csv('sample_data.csv', nrows=1000)
        
        print(f"Loaded {len(df)} rows")
        print(f"Columns: {list(df.columns)}")
        print(f"Data types: {df.dtypes.to_dict()}")
        
       
        print(f"\nNaN values in each column:")
        for col in df.columns:
            nan_count = df[col].isna().sum()
            print(f"  {col}: {nan_count} NaN values")
        
       
        if 'Tag' in df.columns:
            print(f"\nUnique tags found:")
            unique_tags = df['Tag'].value_counts()
            print(unique_tags.head(10))
        
       
        print(f"\nTesting data cleaning...")
        df_clean = df.dropna()
        print(f"After removing NaN: {len(df_clean)} rows")
        
      
        print(f"\nTesting string conversion...")
        try:
            df_clean['Word'] = df_clean['Word'].astype(str)
            df_clean['Tag'] = df_clean['Tag'].astype(str)
            print("String conversion successful")
        except Exception as e:
            print(f"String conversion failed: {e}")
            return False
        
       
        print(f"\nTesting sentence grouping...")
        sentences = []
        current_sentence = []
        current_sentence_num = None
        
        for _, row in df_clean.iterrows():
            sentence_num = str(row['Sentence #']).strip()
            word = str(row['Word']).strip()
            tag = str(row['Tag']).strip()
            
            if not word or not tag:
                continue
            
            if current_sentence_num != sentence_num:
                if current_sentence:
                    sentences.append(current_sentence)
                current_sentence = []
                current_sentence_num = sentence_num
            
            current_sentence.append((word, tag))
        
        if current_sentence:
            sentences.append(current_sentence)
        
        print(f"Found {len(sentences)} sentences")
        
       
        print(f"\nFirst 3 sentences:")
        for i, sentence in enumerate(sentences[:3]):
            text = ' '.join([word for word, tag in sentence])
            entities = [f"{word}({tag})" for word, tag in sentence if tag != 'O']
            print(f"  Sentence {i+1}: {text}")
            print(f"    Entities: {entities}")
        
        return True
        
    except Exception as e:
        print(f"Error testing dataset: {e}")
        return False

def main():
    """
    Main function
    """
    print("TESTING DATASET LOADING")
    print("="*60)
    
    success = test_dataset_sample()
    
    if success:
        print("\n" + "="*60)
        print("DATASET TEST PASSED!")
        print("="*60)
        print("Your dataset can be loaded successfully.")
        print("You can now run: python train_model.py")
    else:
        print("\n" + "="*60)
        print("DATASET TEST FAILED!")
        print("="*60)
        print("There are issues with your dataset.")
        print("Check the error messages above.")

if __name__ == "__main__":
    main() 