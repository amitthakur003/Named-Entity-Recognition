Named Entity Recognition (NER) for News Articles by Amit THakur Shivalik College.
If you want to check HOW TO RUN THE CODE refer to step 4 ! If you want to gain proper insights about the code read all.


1. PROJECT OVERVIEW
This project implements a Named Entity Recognition (NER) system that can identify and classify entities like person names, organizations, and locations in news articles. The system uses spaCy framework with a BiLSTM-CRF architecture to train a custom NER model. It includes data preprocessing, model training, evaluation, and multiple interfaces for testing the trained model. The project is designed to be beginner-friendly and can work with your own CSV dataset or use sample data for demonstration.



2. FOLDER STRUCTURE
- requirements.txt         
- data_preprocessing.py    
- ner_model.py           
- train_model.py         
- test_interface.py       
- web_interface.py       
- trained_ner_model/      
- README.txt    



3. LIBRARIES & ENVIRONMENT SETUP
Required Python libraries:
- pandas==2.0.3          
- numpy==1.24.3          
- scikit-learn==1.3.0    
- spacy==3.6.1           
- transformers==4.33.2   
- torch==2.0.1           
- seaborn==0.12.2       
- matplotlib==3.7.2     
- streamlit==1.27.0     
- plotly==5.16.1         

Setup Instructions:
1. Install Python 3.8 or higher
2. Install dependencies: pip install -r requirements.txt
3. Download spaCy English model: python -m spacy download en_core_web_sm





4. HOW TO RUN THE CODE

Step-by-step execution commands:

1. Install dependencies:
   pip install -r requirements.txt

2. Download spaCy model:
   python -m spacy download en_core_web_sm

3. Train the model:
   python train_model.py
   (This will ask if you want to use your own CSV file or sample data)

4. Test the model using command-line interface:
   python test_interface.py

5. Test the model using web interface:
   python -m streamlit run web_interface.py




Files that need to be configured:
- If you have your own CSV dataset, place it in the project directory
- The CSV should have a 'text' column with news articles
- Optionally include an 'entities' column with JSON-formatted entity annotations




5. INPUT & OUTPUT EXPLANATION
Input:
- CSV file with 'text' column containing news articles
- Each row should contain a news article text
- Optional 'entities' column with JSON annotations like:
  [{"text": "Apple Inc.", "label": "ORG"}, {"text": "Tim Cook", "label": "PERSON"}]

Output:
- Trained NER model saved in 'trained_ner_model/' directory
- Entity predictions with text, label, start position, and end position
- Evaluation metrics (precision, recall, F1-score)
- JSON results file with all detected entities




6. HOW TO TEST WITH NEW DATA
Method 1: Using your own CSV file
1. Prepare a CSV file with a 'text' column containing news articles
2. Place the CSV file in the project directory
3. Run: python train_model.py
4. Choose 'y' when asked to use your own CSV file
5. The model will train on your data  [easy pizy]


There are two interfaces cli and gui explained as method 2,3


Method 2: Using the test interfaces
1. After training, run: python test_interface.py
2. Choose option 2 for interactive mode
3. Enter your own text to test entity recognition



Method 3: Using the web interface
1. After training, run: python -m streamlit run web_interface.py
2. Use the web interface to test single texts or upload CSV files
3. View results with visualizations and highlighted entities



Method 4: Batch processing
1. Prepare a CSV file with 'text' column
2. Use the web interface "Batch Analysis" option
3. Upload your CSV and analyze all texts at once
4. Download results as JSON file



TRAINING PROCESS EXPLANATION
1. Data Preprocessing:
   - Loads CSV data or creates sample data
   - Cleans and normalizes text
   - Extracts entity annotations
   - Converts to spaCy training format
   - Splits data into train/validation/test sets

2. Model Training:
   - Uses spaCy's BiLSTM-CRF architecture
   - Trains for 30 epochs by default
   - Supports 16 entity types (PERSON, ORG, LOC, etc.)
   - Includes dropout and regularization

3. Evaluation:
   - Calculates precision, recall, and F1-score
   - Evaluates on test set
   - Provides detailed entity-level metrics

4. Model Saving:
   - Saves trained model to 'trained_ner_model/' directory
   - Model can be loaded for future predictions




ENTITY TYPES SUPPORTED
- PERSON: Person names
- ORG: Organizations, companies
- LOC: Locations, cities, countries
- FAC: Facilities, buildings
- PRODUCT: Products, brands
- EVENT: Events, conferences
- WORK_OF_ART: Books, movies, songs
- LAW: Legal documents, laws
- LANGUAGE: Languages
- DATE: Dates
- TIME: Times
- PERCENT: Percentages
- MONEY: Monetary amounts
- QUANTITY: Quantities, measurements
- ORDINAL: Ordinal numbers
- CARDINAL: Cardinal numbers



if dataset is properly defined and formating of csv is good then only it will give good results
if you have used the method 2 Using the test interfaces there will be option that if you  want to save click y then a file called ner_results.json will be saved.



This project is designed by Amit Thakur 
www.linkedin.com/in/reachthakuramit
