import spacy
import json
import os
from spacy.training import Example
from spacy.util import minibatch, compounding
import random
from sklearn.metrics import classification_report, precision_recall_fscore_support
import pandas as pd

class NERModel:
    """
    Named Entity Recognition model using spaCy
    """
    
    def __init__(self, model_name="en_core_web_sm"):
        """
        Initialize the NER model
        """
        self.model_name = model_name
        self.nlp = None
        self.trained_model_path = "trained_ner_model"
        
    def load_model(self):
        """
        Load spaCy model
        """
        try:
            self.nlp = spacy.load(self.model_name)
            print(f"Loaded existing model: {self.model_name}")
        except OSError:
            print(f"Model {self.model_name} not found. Creating new model...")
            self.nlp = spacy.blank("en")
           
            if "ner" not in self.nlp.pipe_names:
                ner = self.nlp.add_pipe("ner", last=True)
            else:
                ner = self.nlp.get_pipe("ner")
            
           
            ner.add_label("PERSON")
            ner.add_label("ORG")
            ner.add_label("LOC")
            ner.add_label("FAC")
            ner.add_label("PRODUCT")
            ner.add_label("EVENT")
            ner.add_label("WORK_OF_ART")
            ner.add_label("LAW")
            ner.add_label("LANGUAGE")
            ner.add_label("DATE")
            ner.add_label("TIME")
            ner.add_label("PERCENT")
            ner.add_label("MONEY")
            ner.add_label("QUANTITY")
            ner.add_label("ORDINAL")
            ner.add_label("CARDINAL")
    
    def train_model(self, training_data, validation_data=None, epochs=30):
        """
        Train the NER model
        """
        if self.nlp is None:
            self.load_model()
        
       
        other_pipes = [pipe for pipe in self.nlp.pipe_names if pipe != "ner"]
        with self.nlp.disable_pipes(*other_pipes):
          
            if "ner" not in self.nlp.pipe_names:
                ner = self.nlp.add_pipe("ner", last=True)
            else:
                ner = self.nlp.get_pipe("ner")
            
          
            for label in ["PERSON", "ORG", "LOC", "FAC", "PRODUCT", "EVENT", 
                         "WORK_OF_ART", "LAW", "LANGUAGE", "DATE", "TIME", 
                         "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"]:
                ner.add_label(label)
            
        
            print("Starting training...")
            optimizer = self.nlp.begin_training()
            
            for epoch in range(epochs):
                random.shuffle(training_data)
                losses = {}
                
               
                batches = minibatch(training_data, size=compounding(4.0, 32.0, 1.001))
                
                for batch in batches:
                    examples = []
                    for text, annotations in batch:
                        doc = self.nlp.make_doc(text)
                        example = Example.from_dict(doc, annotations)
                        examples.append(example)
                    
                  
                    self.nlp.update(examples, drop=0.5, losses=losses)
                
               
                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch + 1}/{epochs}, Losses: {losses}")
                
              
                if validation_data and (epoch + 1) % 10 == 0:
                    self.evaluate_model(validation_data)
            
            print("Training completed!")
    
    def evaluate_model(self, test_data):
        """
        Evaluate the model on test data
        """
        if self.nlp is None:
            print("Model not loaded. Please load or train the model first.")
            return
        
        true_entities = []
        pred_entities = []
        
        for text, annotations in test_data:
            doc = self.nlp(text)
            
          
            true_ents = annotations.get('entities', [])
            true_entities.extend([(span[2], 'TRUE') for span in true_ents])
            
           
            pred_ents = [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]
            pred_entities.extend([(span[2], 'PRED') for span in pred_ents])
        
      
        all_labels = list(set([ent[0] for ent in true_entities + pred_entities]))
        
        if all_labels:
            
            y_true = [ent[0] for ent in true_entities]
            y_pred = [ent[0] for ent in pred_entities]
            
           
            max_len = max(len(y_true), len(y_pred))
            y_true.extend(['O'] * (max_len - len(y_true)))
            y_pred.extend(['O'] * (max_len - len(y_pred)))
            
            try:
                report = classification_report(y_true, y_pred, labels=all_labels, output_dict=True)
                print(f"Evaluation Results:")
                print(f"Overall Precision: {report['weighted avg']['precision']:.3f}")
                print(f"Overall Recall: {report['weighted avg']['recall']:.3f}")
                print(f"Overall F1-Score: {report['weighted avg']['f1-score']:.3f}")
                return report
            except:
                print("Could not calculate metrics due to insufficient data")
                return None
    
    def predict_entities(self, text):
        """
        Predict entities in a given text
        """
        if self.nlp is None:
            print("Model not loaded. Please load or train the model first.")
            return []
        
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'label': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char
            })
        
        return entities
    
    def save_model(self, path=None):
        """
        Save the trained model
        """
        if self.nlp is None:
            print("No model to save. Please train the model first.")
            return
        
        save_path = path or self.trained_model_path
        self.nlp.to_disk(save_path)
        print(f"Model saved to: {save_path}")
    
    def load_trained_model(self, path=None):
        """
        Load a trained model
        """
        load_path = path or self.trained_model_path
        
        if os.path.exists(load_path):
            self.nlp = spacy.load(load_path)
            print(f"Loaded trained model from: {load_path}")
            return True
        else:
            print(f"Trained model not found at: {load_path}")
            return False
    
    def create_training_examples(self, training_data):
        """
        Convert training data to spaCy format
        """
        examples = []
        
        for item in training_data:
            text = item['text']
            entities = item['entities']
            
           
            annotations = {
                'entities': entities
            }
            
            examples.append((text, annotations))
        
        return examples
    
    def test_model(self, test_texts):
        """
        Test the model on a list of texts
        """
        if self.nlp is None:
            print("Model not loaded. Please load or train the model first.")
            return
        
        results = []
        
        for text in test_texts:
            entities = self.predict_entities(text)
            results.append({
                'text': text,
                'entities': entities
            })
        
        return results

def create_sample_training_data():
    """
    Create sample training data for demonstration
    """
    training_data = [
        {
            'text': 'Apple Inc. CEO Tim Cook announced new products at the headquarters in Cupertino, California.',
            'entities': [(0, 9, 'ORG'), (13, 21, 'PERSON'), (22, 29, 'PERSON'), (60, 69, 'LOC'), (71, 81, 'LOC')]
        },
        {
            'text': 'Microsoft Corporation\'s Bill Gates visited New York City for a technology conference.',
            'entities': [(0, 22, 'ORG'), (25, 35, 'PERSON'), (36, 42, 'PERSON'), (50, 63, 'LOC'), (64, 68, 'LOC')]
        },
        {
            'text': 'Google\'s Sundar Pichai spoke at the annual meeting in San Francisco.',
            'entities': [(0, 6, 'ORG'), (9, 16, 'PERSON'), (17, 23, 'PERSON'), (50, 63, 'LOC')]
        },
        {
            'text': 'Tesla CEO Elon Musk tweeted about the company\'s new factory in Austin, Texas.',
            'entities': [(0, 5, 'ORG'), (9, 13, 'PERSON'), (14, 18, 'PERSON'), (58, 63, 'LOC'), (65, 70, 'LOC')]
        },
        {
            'text': 'Amazon founder Jeff Bezos announced plans for a new office in Seattle, Washington.',
            'entities': [(0, 6, 'ORG'), (14, 18, 'PERSON'), (19, 24, 'PERSON'), (58, 65, 'LOC'), (67, 76, 'LOC')]
        }
    ]
    
    return training_data

if __name__ == "__main__":
   
    ner_model = NERModel()
    
    
    training_data = create_sample_training_data()
    
   
    ner_model.train_model(training_data, epochs=20)
    
  
    test_texts = [
        "Apple CEO Tim Cook visited San Francisco.",
        "Microsoft's Bill Gates spoke at the conference in New York.",
        "Google's Sundar Pichai announced new features."
    ]
    
    results = ner_model.test_model(test_texts)
    
    print("\nTest Results:")
    for result in results:
        print(f"\nText: {result['text']}")
        print("Entities found:")
        for entity in result['entities']:
            print(f"  - {entity['text']} ({entity['label']})")
    
    
    ner_model.save_model() 