# This script helps with initial installation and environment setup and you can check everything is working or not.
import subprocess
import sys
import os

def run_command(command, description):
    """
    Run a command and handle errors
    """
    print(f"\n{description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"{description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error during {description}: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """
    Check if Python version is compatible
    """
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    else:
        print(f"Python version {version.major}.{version.minor}.{version.micro} is compatible")
        return True

def install_dependencies():
    """
    Install required dependencies
    """
    print("\n" + "="*60)
    print("Installing Dependencies")
    print("="*60)
    

    if not os.path.exists('requirements.txt'):
        print("requirements.txt not found!")
        return False
    
   
    print("Trying simple installation first...")
    success = run_command("pip install -r requirements_simple.txt", "Installing basic dependencies")
    
    if not success:
        print("\nSimple installation failed. Trying with upgraded pip and setuptools...")
        
        run_command("python -m pip install --upgrade pip", "Upgrading pip")
        run_command("pip install --upgrade setuptools wheel", "Upgrading setuptools and wheel")
        
       
        success = run_command("pip install -r requirements.txt", "Installing all dependencies")
        
        if not success:
            print("\nStill having issues. Trying individual package installation...")
            packages = [
                "pandas",
                "numpy", 
                "scikit-learn",
                "spacy",
                "streamlit",
                "plotly"
            ]
            
            for package in packages:
                run_command(f"pip install {package}", f"Installing {package}")
    
    return success

def download_spacy_model():
    """
    Download spaCy English model
    """
    print("\n" + "="*60)
    print("Downloading spaCy Model")
    print("="*60)
    
    success = run_command("python -m spacy download en_core_web_sm", "Downloading spaCy English model")
    return success

def test_installation():
    """
    Test if everything is installed correctly
    """
    print("\n" + "="*60)
    print("Testing Installation")
    print("="*60)
    
    test_imports = [
        "import pandas",
        "import numpy", 
        "import spacy",
        "import sklearn",
        "import streamlit",
        "import plotly"
    ]
    
    all_success = True
    for import_statement in test_imports:
        try:
            exec(import_statement)
            print(f"{import_statement} successful")
        except ImportError as e:
            print(f"{import_statement} failed: {e}")
            all_success = False
    
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("spaCy model loaded successfully")
    except Exception as e:
        print(f"spaCy model loading failed: {e}")
        all_success = False
    
    return all_success

def main():
    """
    Main setup function
    """
    print("="*60)
    print("Named Entity Recognition (NER) Project Setup")
    print("="*60)
    
   
    if not check_python_version():
        print("\nPlease upgrade Python to version 3.8 or higher")
        return
    
    if not install_dependencies():
        print("\nFailed to install dependencies. Please check the error messages above.")
        print("\nAlternative installation methods:")
        print("1. Try: pip install --user -r requirements_simple.txt")
        print("2. Try: conda install pandas numpy scikit-learn spacy streamlit plotly")
        print("3. Try installing packages individually: pip install pandas numpy spacy")
        return
    
   
    if not download_spacy_model():
        print("\nFailed to download spaCy model. Please check the error messages above.")
        return
    
  
    if not test_installation():
        print("\nSome components failed to install correctly. Please check the error messages above.")
        return
    
    print("\n" + "="*60)
    print("SETUP COMPLETE!")
    print("="*60)
    print("\nYou can now run the following commands:")
    print("1. Train the model: python train_model.py")
    print("2. Test with command line: python test_interface.py")
    print("3. Test with web interface: streamlit run web_interface.py")
    print("\nFor more information, see README.txt")

if __name__ == "__main__":
    main() 