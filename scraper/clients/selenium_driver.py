import logging
import os
import time
from typing import Optional

from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from config.settings import Config

logger = logging.getLogger(__name__)


class SeleniumDriver:
    """
    Selenium WebDriver context manager for thread-safe browser automation.
    """
    
    def __init__(self, auto_init: bool = True):
        self.driver: Optional[webdriver.Chrome] = None
        self._initialized = False
        if auto_init:
            self._init_driver()
    
    def __enter__(self):
        """Initialize the driver when entering the context"""
        if not self._initialized:
            self._init_driver()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Clean up the driver when exiting the context"""
        self.cleanup()
        return False
    
    def _init_driver(self) -> None:
        """Initialize Selenium WebDriver with headless Chrome"""
        if self._initialized:
            return

        try:
            logger.info("Initializing Selenium WebDriver...")
            
            chrome_options = Options()
            chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            chrome_options.add_argument('--window-size=1920,1080')
            chrome_options.add_argument('--disable-blink-features=AutomationControlled')
            chrome_options.add_argument(f'user-agent={Config.USER_AGENT}')
            
            chrome_options.binary_location = os.getenv('CHROME_BIN', '/usr/bin/chromium')
            service = Service(os.getenv('CHROMEDRIVER_PATH', '/usr/bin/chromedriver'))
            
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
            self.driver.set_page_load_timeout(30)
            self._initialized = True
            
            logger.info("Selenium WebDriver initialized")

        except Exception as e:
            logger.error(f"Error initializing Selenium: {e}")
            raise
    
    def get_page(self, url: str, wait_time: int = 3) -> Optional[BeautifulSoup]:
        """
        Fetch and parse a page using Selenium for JS execution.

        Args:
            url: URL to fetch
            wait_time: Wait time after loading the page (seconds)

        Returns:
            BeautifulSoup object or None on error
        """
        if not self._initialized or self.driver is None:
            logger.error("Driver not initialized")
            return None
        
        try:
            self.driver.get(url)
            time.sleep(wait_time)
            
            # Wait for the body to load
            try:
                WebDriverWait(self.driver, 10).until(
                    EC.presence_of_element_located((By.TAG_NAME, "body"))
                )
            except TimeoutException:
                logger.warning("Timed out waiting for page body")

            page_source = self.driver.page_source
            soup = BeautifulSoup(page_source, 'lxml')
            logger.info(f"Page loaded ({len(page_source)})")

            return soup

        except Exception as e:
            logger.error(f"Unexpected error fetching page: {e}")
            return None

    def cleanup(self) -> None:
        """Clean up the driver resources"""
        if self.driver is not None:
            try:
                self.driver.quit()
                logger.info("Selenium WebDriver closed")
            except Exception as e:
                logger.error(f"Error closing driver: {e}")
            finally:
                self.driver = None
                self._initialized = False
