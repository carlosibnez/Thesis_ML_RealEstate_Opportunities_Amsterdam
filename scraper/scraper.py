import time
from datetime import datetime, timedelta
from typing import List, Dict

from bs4 import BeautifulSoup

from clients.backend_client import BackendClient
from clients.logger import setup_logger
from clients.selenium_driver import SeleniumDriver
from config.settings import Config
from processors.extractors import PropertyExtractor

logger = setup_logger('scraper')

logger.info("Starting Funda scraping for Amsterdam")


class FundaScraper:
    """
    Main Funda property scraper for Amsterdam.

    Orchestrates the process: Search -> Extraction -> Backend.
    """
    
    def __init__(self):
        self.driver = SeleniumDriver()
        self.extractor = PropertyExtractor()
        self.backend_client = BackendClient()
    
    def get_property_links(self, soup: BeautifulSoup) -> List[str]:
        """Extract property links from search page"""
        links = []
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            if ('/koop/' in href and 
                href not in links and
                '/bladeren' not in href and
                '/zoeken' not in href and
                '/kaart' not in href and
                len(href.split('/')) >= 4):
                
                if not href.startswith('http'):
                    href = Config.FUNDA_BASE_URL + href
                
                links.append(href)
        
        unique_links = list(set(links))
        logger.info(f"Found {len(unique_links)} property links")
        
        return unique_links

    def scrape_page(self, page_num: int) -> List[Dict]:
        """
        Scrape a single search results page.

        Args:
            page_num: Page number

        Returns:
            List of properties extracted from the page
        """
        logger.info(f"PAGE: {page_num}")
        
        search_url = f"{Config.FUNDA_AMSTERDAM_SEARCH_URL}&search_result={page_num}"
        soup = self.driver.get_page(search_url)
        
        if not soup:
            logger.warning(f"Could not load page {page_num}")
            return []
        
        links = self.get_property_links(soup)
        properties = []
        
        for i, link in enumerate(links, 1):
            logger.info(f"  [{i}/{len(links)}] Processing property...")
            
            time.sleep(Config.DELAY_BETWEEN_REQUESTS)  # Rate limit
            
            prop_soup = self.driver.get_page(link)
            if not prop_soup:
                continue
            
            prop_data = self.extractor.extract(prop_soup, link)
            
            if prop_data and prop_data.get('price'):
                properties.append(prop_data)
                title = prop_data.get('title', '')[:50]
                price = prop_data.get('price', 0)
                logger.info(f"  {title} - €{price}")
            else:
                logger.info(f"Error extracting property information")
        
        return properties

    def scrape_multiple_pages(self, num_pages: int = None, max_pages: int = None) -> int:
        """
        Scrape multiple results pages and save after each page.

        Args:
            num_pages: Specific number of pages (None = all available)
            max_pages: Safety limit (None = use Config.MAX_PAGES)

        Returns:
            Total properties successfully saved
        """
        # Use MAX_PAGES from Config if not specified
        if max_pages is None:
            max_pages = Config.MAX_PAGES

        if num_pages is None:
            logger.info(f"Scraping all available pages (max: {max_pages})")
            scrape_all = True
            num_pages = max_pages
        else:
            logger.info(f"Scraping {num_pages} pages")
            scrape_all = False
        
        total_saved = 0
        
        for page_num in range(1, num_pages + 1):
            properties = self.scrape_page(page_num)
            
            # Stop if there are no more properties
            if not properties and scrape_all:
                logger.info(f"No more properties. Total pages: {page_num - 1}")
                break

            # Save properties after each page
            if properties:
                saved_count = self.backend_client.send_properties(properties)
                total_saved += saved_count
                logger.info(f"Page {page_num}: {saved_count}/{len(properties)} properties saved (Total: {total_saved})")

            # Wait between pages
            if page_num < num_pages:
                logger.info(f"Waiting {Config.DELAY_BETWEEN_REQUESTS} seconds before the next page")
                time.sleep(Config.DELAY_BETWEEN_REQUESTS)
        
        return total_saved
    
    def run(self) -> int:
        """
        Run the complete scraping

        Returns:
            Number of properties saved to the backend
        """
        try:
            logger.info("STARTING THE SCRAPING")

            # 1. Mark all existing properties as inactive
            logger.info("Marking existing properties as inactive")
            self.backend_client.mark_all_inactive()

            # 2. Scrape current properties (saved after each page)
            total_saved = self.scrape_multiple_pages(num_pages=None)

            if total_saved > 0:
                logger.info(f"TOTAL SCRAPED: {total_saved} properties saved in total")
                return total_saved
            else:
                logger.warning("No properties were obtained")
                return 0

        except Exception as e:
            logger.error(f"Error during scraping: {e}")
            return 0

    def cleanup(self):
        """Clean up resources"""
        if self.driver:
            self.driver.cleanup()


def main():
    """Main function -> Continuous infinite scraping loop"""

    logger.info("Waiting 30 seconds for the backend to be ready...")
    time.sleep(30)

    scraper = FundaScraper()

    try:
        while True:
            try:
                scraper.run()

                hours = Config.SCRAPER_INTERVAL_HOURS
                next_run = datetime.now() + timedelta(hours=hours)
                logger.info(f"Waiting {hours} hours until the next scraping")
                logger.info(f"Next run: {next_run}")
                time.sleep(hours * 3600)

            except Exception as e:
                logger.error(f"ERROR during scraping: {e}")
                time.sleep(3600)

    finally:
        scraper.cleanup()


if __name__ == "__main__":
    main()
