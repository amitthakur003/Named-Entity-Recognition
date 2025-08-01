import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
import json

class DataPreprocessor:
    """
    A class to preprocess news articles data for Named Entity Recognition (NER)
    """
    
    def __init__(self):
        self.entity_mapping = {
            'PERSON': 'PERSON',
            'ORG': 'ORG', 
            'LOC': 'LOC',
            'GPE': 'LOC',  
            'FAC': 'FAC',  
            'PRODUCT': 'PRODUCT',
            'EVENT': 'EVENT',
            'WORK_OF_ART': 'WORK_OF_ART',
            'LAW': 'LAW',
            'LANGUAGE': 'LANGUAGE',
            'DATE': 'DATE',
            'TIME': 'TIME',
            'PERCENT': 'PERCENT',
            'MONEY': 'MONEY',
            'QUANTITY': 'QUANTITY',
            'ORDINAL': 'ORDINAL',
            'CARDINAL': 'CARDINAL'
        }
    
    def load_csv_data(self, file_path):
        """
        Load data from CSV file
        Handles both formats:
        1. Standard format: 'text' column with 'entities' column
        2. NER dataset format: 'Sentence #', 'Word', 'POS', 'Tag' columns
        """
        try:
            # Load CSV with proper data types
            df = pd.read_csv(file_path, dtype={
                'Sentence #': str,
                'Word': str,
                'POS': str,
                'Tag': str
            })
            print(f"Loaded {len(df)} rows from {file_path}")
            print(f"Columns found: {list(df.columns)}")
          
            if 'Word' in df.columns and 'Tag' in df.columns:
                print("Detected NER dataset format. Converting to training format...")
                return self.convert_ner_dataset_format(df)
            elif 'text' in df.columns:
                print("Detected standard format with 'text' column.")
                return df
            else:
                print("Unknown format. Creating sample data instead.")
                return self.create_sample_data(100)
                
        except Exception as e:
            print(f"Error loading CSV file: {e}")
            return None
    
    def convert_ner_dataset_format(self, df):
        """
        Convert NER dataset format (Word, Tag) to training format (text, entities)
        """
        print("Converting NER dataset format...")
        
        df = df.dropna()  # Remove any NaN values
        
        df['Sentence #'] = df['Sentence #'].astype(str)
        df['Word'] = df['Word'].astype(str)
        df['Tag'] = df['Tag'].astype(str)
        
        df = df[df['Word'].str.strip() != '']
        df = df[df['Tag'].str.strip() != '']
        
        print(f"Cleaned data: {len(df)} rows")
        
        sentences = []
        current_sentence = []
        current_sentence_num = None
        
        for _, row in df.iterrows():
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
        
        # Limit to first 10000 sentences for memory efficiency as having a slow laptop myself this is imp
        if len(sentences) > 10000:
            print(f"Large dataset detected. Limiting to first 10,000 sentences for training.")
            sentences = sentences[:10000]
        
     
        training_data = []
        for sentence in sentences:
            
            text = ' '.join([word for word, tag in sentence])
            
            entities = []
            current_entity = None
            entity_text = ""
            
            for i, (word, tag) in enumerate(sentence):
                if tag != 'O':  # Not 'O' means it's an entity
                    if current_entity is None:
                        
                        current_entity = tag
                        entity_text = word
                    elif tag == current_entity:
                      
                        entity_text += " " + word
                    else:
                        
                        if current_entity:
                            entities.append({
                                'text': entity_text,
                                'label': current_entity
                            })
                        current_entity = tag
                        entity_text = word
                else:
                    # 'O' tag, save current entity if exists
                    if current_entity:
                        entities.append({
                            'text': entity_text,
                            'label': current_entity
                        })
                        current_entity = None
            
          
            if current_entity:
                entities.append({
                    'text': entity_text,
                    'label': current_entity
                })
            
       
            training_data.append({
                'text': text,
                'entities': entities
            })
        
        
        result_df = pd.DataFrame({
            'text': [item['text'] for item in training_data],
            'entities': [json.dumps(item['entities']) for item in training_data]
        })
        
        print(f"Converted to {len(result_df)} training examples")
        return result_df
    
    def clean_text(self, text):
        """
        Clean and normalize text data
        """
        if pd.isna(text):
            return ""
        
      
        text = str(text)
        
     
        text = re.sub(r'\s+', ' ', text)
        
      
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        
        text = text.strip()
        
        return text
    
    def create_sample_data(self, num_samples=100):
        """
        Create sample training data if no dataset is provided
        """
        sample_articles = [
            "Apple Inc. CEO Tim Cook announced new products at the headquarters in Cupertino, California.",
            "Microsoft Corporation's Bill Gates visited New York City for a technology conference.",
            "Google's Sundar Pichai spoke at the annual meeting in San Francisco.",
            "Tesla CEO Elon Musk tweeted about the company's new factory in Austin, Texas.",
            "Amazon founder Jeff Bezos announced plans for a new office in Seattle, Washington.",
            "Facebook's Mark Zuckerberg attended a conference in London, England.",
            "Netflix CEO Reed Hastings discussed streaming services in Los Angeles, California.",
            "Twitter's Jack Dorsey spoke about social media in San Francisco, California.",
            "Uber CEO Dara Khosrowshahi announced new features in New York City.",
            "Airbnb's Brian Chesky discussed travel trends in Paris, France."
        ]
        
        # Create sample entities for each article
        sample_entities = [
            [{"text": "Apple Inc.", "label": "ORG"}, {"text": "Tim Cook", "label": "PERSON"}, {"text": "Cupertino", "label": "LOC"}, {"text": "California", "label": "LOC"}],
            [{"text": "Microsoft Corporation", "label": "ORG"}, {"text": "Bill Gates", "label": "PERSON"}, {"text": "New York City", "label": "LOC"}],
            [{"text": "Google", "label": "ORG"}, {"text": "Sundar Pichai", "label": "PERSON"}, {"text": "San Francisco", "label": "LOC"}],
            [{"text": "Tesla", "label": "ORG"}, {"text": "Elon Musk", "label": "PERSON"}, {"text": "Austin", "label": "LOC"}, {"text": "Texas", "label": "LOC"}],
            [{"text": "Amazon", "label": "ORG"}, {"text": "Jeff Bezos", "label": "PERSON"}, {"text": "Seattle", "label": "LOC"}, {"text": "Washington", "label": "LOC"}],
            [{"text": "Facebook", "label": "ORG"}, {"text": "Mark Zuckerberg", "label": "PERSON"}, {"text": "London", "label": "LOC"}, {"text": "England", "label": "LOC"}],
            [{"text": "Netflix", "label": "ORG"}, {"text": "Reed Hastings", "label": "PERSON"}, {"text": "Los Angeles", "label": "LOC"}, {"text": "California", "label": "LOC"}],
            [{"text": "Twitter", "label": "ORG"}, {"text": "Jack Dorsey", "label": "PERSON"}, {"text": "San Francisco", "label": "LOC"}, {"text": "California", "label": "LOC"}],
            [{"text": "Uber", "label": "ORG"}, {"text": "Dara Khosrowshahi", "label": "PERSON"}, {"text": "New York City", "label": "LOC"}],
            [{"text": "Airbnb", "label": "ORG"}, {"text": "Brian Chesky", "label": "PERSON"}, {"text": "Paris", "label": "LOC"}, {"text": "France", "label": "LOC"}]
        ]
        
        
        articles = sample_articles * (num_samples // len(sample_articles) + 1)
        entities = sample_entities * (num_samples // len(entities) + 1)
        
       
        df = pd.DataFrame({
            'text': articles[:num_samples],
            'entities': [json.dumps(entities[i % len(entities)]) for i in range(num_samples)]
        })
        
        return df
    
    def prepare_training_data(self, df):
        """
        Prepare data for training by cleaning text and extracting entities
        """
        df['cleaned_text'] = df['text'].apply(self.clean_text)
        
        df['extracted_entities'] = df['entities'].apply(self.extract_entities)
        
        return df
    
    def extract_entities(self, entities_str):
        """
        Extract entities from JSON string
        """
        try:
            if pd.isna(entities_str):
                return []
            entities = json.loads(entities_str)
            return entities
        except:
            return []
    
    def create_spacy_format(self, df):
        """
        Convert data to spaCy training format
        """
        training_data = []
        
        for _, row in df.iterrows():
            text = row['cleaned_text']
            entities = row['extracted_entities']
            
            entity_spans = []
            for entity in entities:
                entity_text = entity['text']
                entity_label = entity['label']
                
                start = text.find(entity_text)
                if start != -1:
                    end = start + len(entity_text)
                    entity_spans.append((start, end, entity_label))
            
            entity_spans.sort(key=lambda x: x[0])
            
            spacy_format = {
                'text': text,
                'entities': entity_spans
            }
            
            training_data.append(spacy_format)
        
        return training_data
    
    def split_data(self, data, test_size=0.2, val_size=0.1):
        """
        Split data into train, validation, and test sets
        """
        # First split: train+val vs test
        train_val, test_data = train_test_split(data, test_size=test_size, random_state=42)
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        train_data, val_data = train_test_split(train_val, test_size=val_size_adjusted, random_state=42)
        
        return train_data, val_data, test_data

if __name__ == "__main__":
    
    preprocessor = DataPreprocessor()
    
    sample_df = preprocessor.create_sample_data(50)
    print("Sample data created:")
    print(sample_df.head())
    
    prepared_df = preprocessor.prepare_training_data(sample_df)
    print("\nPrepared data:")
    print(prepared_df.head())
    
    spacy_data = preprocessor.create_spacy_format(prepared_df)
    print(f"\nConverted {len(spacy_data)} samples to spaCy format")
    
    train_data, val_data, test_data = preprocessor.split_data(spacy_data)
    print(f"Data split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}") 