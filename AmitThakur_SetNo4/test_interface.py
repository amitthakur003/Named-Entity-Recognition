#Test Interface for Named Entity Recognition (NER) Model
# This script provides an interactive interface to test the trained model
import os
import sys
from ner_model import NERModel
import json

def print_banner():
    """
    Print application banner
    
    """
    print("=" * 60)
    print("Named Entity Recognition (NER) Test Interface")
    print("=" * 60)
    print("This interface allows you to test the trained NER model")
    print("with your own text inputs.")
    print("=" * 60)
    print("this is a test by Amit Thakur")

def load_model():
    """
    Load the trained model
    """
    ner_model = NERModel()
    
    # Try to load trained model
    if ner_model.load_trained_model():
        return ner_model
    else:
        print("No trained model found!")
        print("Please run 'python train_model.py' first to train the model.")
        return None

def test_single_text(ner_model, text):
    """
    Test a single text input
    """
    print(f"\nAnalyzing text: '{text}'")
    print("-" * 50)
    
    
    entities = ner_model.predict_entities(text)
    
    if entities:
        print("Entities found:")
        for i, entity in enumerate(entities, 1):
            print(f"  {i}. {entity['text']} ({entity['label']})")
            print(f"     Position: {entity['start']}-{entity['end']}")
    else:
        print("No entities detected in this text.")
    
    return entities

def test_multiple_texts(ner_model):
    """
    Test multiple predefined texts
    """
    test_texts = [
        "Apple CEO Tim Cook announced new products at the headquarters in Cupertino, California.",
        "Microsoft's Bill Gates visited New York City for a technology conference.",
        "Google's Sundar Pichai spoke at the annual meeting in San Francisco.",
        "Tesla CEO Elon Musk tweeted about the company's new factory in Austin, Texas.",
        "Amazon founder Jeff Bezos discussed e-commerce trends in Seattle, Washington.",
        "Facebook's Mark Zuckerberg attended a conference in London, England.",
        "Netflix CEO Reed Hastings announced new streaming features in Los Angeles.",
        "Twitter's Jack Dorsey spoke about social media trends in San Francisco.",
        "Uber CEO Dara Khosrowshahi announced new features in New York City.",
        "Airbnb's Brian Chesky discussed travel trends in Paris, France."
    ]
    
    print("\nTesting with predefined texts:")
    print("=" * 60)
    
    all_results = []
    for i, text in enumerate(test_texts, 1):
        print(f"\n{i}. {text}")
        entities = test_single_text(ner_model, text)
        all_results.append({
            'text': text,
            'entities': entities
        })
    
    return all_results

def interactive_mode(ner_model):
    """
    Interactive mode for user input
    """
    print("\nInteractive Mode - Enter your own texts")
    print("Type 'quit' to exit")
    print("-" * 40)
    
    while True:
        text = input("\nEnter text to analyze: ").strip()
        
        if text.lower() == 'quit':
            break
        
        if not text:
            print("Please enter some text.")
            continue
        
        test_single_text(ner_model, text)

def save_results(results, filename="ner_results.json"):
    """
    Save results to JSON file
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to: {filename}")
    except Exception as e:
        print(f"Error saving results: {e}")

def main():
    """
    Main function
    """
    print_banner()
    
    # Load model
    ner_model = load_model()
    if ner_model is None:
        return
    
    while True:
        print("\nChoose an option:")
        print("1. Test with predefined texts")
        print("2. Interactive mode (enter your own texts)")
        print("3. Test a single text")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == '1':
            results = test_multiple_texts(ner_model)
            
            # Ask if user wants to save results
            save_choice = input("\nDo you want to save the results? (y/n): ").lower()
            if save_choice == 'y':
                save_results(results)
        
        elif choice == '2':
            interactive_mode(ner_model)
        
        elif choice == '3':
            text = input("Enter text to analyze: ").strip()
            if text:
                test_single_text(ner_model, text)
            else:
                print("Please enter some text.")
        
        elif choice == '4':
            print("\nThank you for using the NER Test Interface!")
            break
        
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")
            

if __name__ == "__main__":
    main() 
    
    
    
    
    
    
    
    