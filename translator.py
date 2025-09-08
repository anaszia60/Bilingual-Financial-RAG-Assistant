"""
Translation functionality for Urdu and English using googletrans.
"""

import time
from typing import Optional, Dict, Any
import streamlit as st
from googletrans import Translator, LANGUAGES
import re


class TranslationManager:
    """Handles translation between Urdu and English using googletrans."""
    
    def __init__(self):
        """Initialize the translation manager."""
        self.translator = Translator()
        self.supported_languages = {
            'english': 'en',
            'urdu': 'ur',
            'اردو': 'ur'
        }
        self.retry_attempts = 3
        self.retry_delay = 1  # seconds
    
    def detect_language(self, text: str) -> Optional[str]:
        """
        Detect the language of the given text.
        
        Args:
            text: Text to detect language for
            
        Returns:
            Language code or None if detection fails
        """
        if not text or not text.strip():
            return None
        
        try:
            detection = self.translator.detect(text)
            return detection.lang
        except Exception as e:
            st.warning(f"Language detection failed: {e}")
            return None
    
    def translate_text(self, text: str, target_language: str, source_language: str = 'auto') -> Optional[str]:
        """
        Translate text to target language.
        
        Args:
            text: Text to translate
            target_language: Target language code
            source_language: Source language code (default: 'auto')
            
        Returns:
            Translated text or None if translation fails
        """
        if not text or not text.strip():
            return text
        
        # Clean text before translation
        text = self._clean_text_for_translation(text)
        
        for attempt in range(self.retry_attempts):
            try:
                result = self.translator.translate(
                    text, 
                    dest=target_language, 
                    src=source_language
                )
                return result.text
            except Exception as e:
                if attempt < self.retry_attempts - 1:
                    st.warning(f"Translation attempt {attempt + 1} failed: {e}. Retrying...")
                    time.sleep(self.retry_delay)
                else:
                    st.error(f"Translation failed after {self.retry_attempts} attempts: {e}")
                    return None
        
        return None
    
    def translate_to_urdu(self, text: str) -> Optional[str]:
        """
        Translate text to Urdu.
        
        Args:
            text: Text to translate
            
        Returns:
            Translated text in Urdu or None if translation fails
        """
        return self.translate_text(text, 'ur', 'en')
    
    def translate_to_english(self, text: str) -> Optional[str]:
        """
        Translate text to English.
        
        Args:
            text: Text to translate
            
        Returns:
            Translated text in English or None if translation fails
        """
        return self.translate_text(text, 'en', 'ur')
    
    def translate_based_on_language(self, text: str, target_language: str) -> Optional[str]:
        """
        Translate text based on the target language selection.
        
        Args:
            text: Text to translate
            target_language: Target language ('urdu' or 'english')
            
        Returns:
            Translated text or original text if no translation needed
        """
        if not text or not text.strip():
            return text
        
        # Normalize target language
        target_lang = target_language.lower().strip()
        
        if target_lang in ['urdu', 'اردو']:
            return self.translate_to_urdu(text)
        elif target_lang in ['english', 'en']:
            return self.translate_to_english(text)
        else:
            # If target language is not recognized, return original text
            st.warning(f"Unsupported target language: {target_language}")
            return text
    
    def _clean_text_for_translation(self, text: str) -> str:
        """
        Clean text before translation to improve accuracy.
        
        Args:
            text: Text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return text
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere with translation
        text = re.sub(r'[^\w\s.,!?;:()\-]', '', text)
        
        # Ensure text is not too long (Google Translate has limits)
        if len(text) > 5000:
            text = text[:5000] + "..."
        
        return text.strip()
    
    def get_supported_languages(self) -> Dict[str, str]:
        """
        Get list of supported languages.
        
        Returns:
            Dictionary mapping language names to codes
        """
        return self.supported_languages.copy()
    
    def validate_language(self, language: str) -> bool:
        """
        Validate if a language is supported.
        
        Args:
            language: Language name or code to validate
            
        Returns:
            True if supported, False otherwise
        """
        if not language:
            return False
        
        language_lower = language.lower().strip()
        return language_lower in self.supported_languages
    
    def get_language_code(self, language: str) -> Optional[str]:
        """
        Get language code for a given language name.
        
        Args:
            language: Language name
            
        Returns:
            Language code or None if not found
        """
        if not language:
            return None
        
        language_lower = language.lower().strip()
        return self.supported_languages.get(language_lower)
    
    def format_urdu_text(self, text: str) -> str:
        """
        Format Urdu text for proper display with RTL alignment.
        
        Args:
            text: Urdu text to format
            
        Returns:
            Formatted HTML for Urdu text display
        """
        if not text:
            return ""
        
        # Clean the text
        text = self._clean_text_for_translation(text)
        
        # Format with RTL alignment
        return f"""
        <div dir="rtl" style="
            text-align: right; 
            font-family: 'Noto Sans Arabic', 'Arial Unicode MS', Arial, sans-serif;
            font-size: 16px;
            line-height: 1.6;
            direction: rtl;
            unicode-bidi: bidi-override;
        ">
            {text}
        </div>
        """
    
    def format_english_text(self, text: str) -> str:
        """
        Format English text for proper display.
        
        Args:
            text: English text to format
            
        Returns:
            Formatted HTML for English text display
        """
        if not text:
            return ""
        
        # Clean the text
        text = self._clean_text_for_translation(text)
        
        # Format with LTR alignment
        return f"""
        <div dir="ltr" style="
            text-align: left; 
            font-family: Arial, sans-serif;
            font-size: 16px;
            line-height: 1.6;
        ">
            {text}
        </div>
        """
    
    def format_text_by_language(self, text: str, language: str) -> str:
        """
        Format text based on the target language.
        
        Args:
            text: Text to format
            language: Target language
            
        Returns:
            Formatted HTML for text display
        """
        if not text:
            return ""
        
        language_lower = language.lower().strip()
        
        if language_lower in ['urdu', 'اردو']:
            return self.format_urdu_text(text)
        else:
            return self.format_english_text(text)
    
    def get_translation_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the translation system.
        
        Returns:
            Dictionary containing translation statistics
        """
        return {
            "supported_languages": list(self.supported_languages.keys()),
            "language_codes": list(self.supported_languages.values()),
            "retry_attempts": self.retry_attempts,
            "retry_delay": self.retry_delay
        }


