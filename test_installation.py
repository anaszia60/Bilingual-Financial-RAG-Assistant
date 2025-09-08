"""
Test script to verify all dependencies are properly installed.
"""

import sys
import importlib

def test_imports():
    """Test if all required modules can be imported."""
    required_modules = [
        'streamlit',
        'sentence_transformers',
        'faiss',
        'PyPDF2',
        'docx',
        'googletrans',
        'google.generativeai',
        'dotenv',
        'numpy',
        'pandas'
    ]
    
    failed_imports = []
    
    print("Testing imports...")
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("Please install missing dependencies using: pipr install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies are properly installed!")
        return True

def test_custom_modules():
    """Test if custom modules can be imported."""
    custom_modules = [
        'utils',
        'chunking',
        'embedding',
        'retriever',
        'translator'
    ]
    
    print("\nTesting custom modules...")
    failed_imports = []
    
    for module in custom_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import custom modules: {', '.join(failed_imports)}")
        return False
    else:
        print("\n✅ All custom modules are working!")
        return True

def test_environment():
    """Test environment setup."""
    print("\nTesting environment...")
    
    try:
        from dotenv import load_dotenv
        load_dotenv()
        
        import os
        api_key = os.getenv('GEMINI_API_KEY')
        
        if api_key:
            print("✅ GEMINI_API_KEY found in environment")
        else:
            print("⚠️ GEMINI_API_KEY not found - please set it in .env file")
        
        return True
    except Exception as e:
        print(f"❌ Environment test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("RAG Application Installation Test")
    print("=" * 50)
    
    all_passed = True
    
    # Test imports
    if not test_imports():
        all_passed = False
    
    # Test custom modules
    if not test_custom_modules():
        all_passed = False
    
    # Test environment
    if not test_environment():
        all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All tests passed! The application should work correctly.")
        print("\nTo start the application, run:")
        print("streamlit run main.py")
    else:
        print("❌ Some tests failed. Please fix the issues above.")
    print("=" * 50)

if __name__ == "__main__":
    main()



