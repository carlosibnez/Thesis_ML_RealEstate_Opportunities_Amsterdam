import requests
from typing import List, Dict
import logging

from config.settings import Config

logger = logging.getLogger(__name__)


class BackendClient:
    """HTTP client for sending properties to the Django backend."""

    def __init__(self, api_url: str = None):
        """
        Initialize the backend client.

        Args:
            api_url: API URL (uses Config.BACKEND_API_URL by default)
        """
        self.api_url = api_url or Config.BACKEND_API_URL
    
    def mark_all_inactive(self) -> bool:
        """
        Mark all properties as inactive before starting scraping.
        Properties that are found will be marked as active again.

        Returns:
            True if successful, False if it fails
        """
        try:
            # Call the mark_all_inactive endpoint
            mark_url = self.api_url.rstrip('/') + '/mark_all_inactive/'
            response = requests.post(mark_url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                logger.info(f"{data.get('message', 'Properties marked as inactive')}")
                return True
            else:
                logger.warning(f"Error marking properties as inactive: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"Error in mark_all_inactive: {e}")
            return False
    
    def send_properties(self, properties: List[Dict]) -> int:
        """
        Send properties to the backend. Filters only Amsterdam before sending.

        Args:
            properties: List of extracted properties

        Returns:
            Number of properties successfully saved
        """
        # Filter only Amsterdam properties
        amsterdam_props = [
            p for p in properties
            if p.get('city', '').lower() == 'amsterdam'
        ]

        logger.info(f"Sending {len(amsterdam_props)} Amsterdam properties to the backend")

        success_count = 0
        for prop in amsterdam_props:
            if self._send_single(prop):
                success_count += 1

        logger.info(f"Saved {success_count}/{len(amsterdam_props)} properties to database")
        return success_count
    
    def _send_single(self, property_data: Dict) -> bool:
        """
        Send a single property to the backend.

        Args:
            property_data: Dictionary with the property data

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            response = requests.post(
                self.api_url,
                json=property_data,
                timeout=10
            )
            
            if response.status_code in [200, 201]:
                return True
            else:
                logger.warning(f"Error {response.status_code} sending property")
                return False

        except requests.exceptions.Timeout:
            logger.error("Timeout sending property to the backend")
            return False
        except requests.exceptions.ConnectionError:
            logger.error("Connection error with the backend")
            return False
        except Exception as e:
            logger.error(f"Unexpected error sending property: {e}")
            return False
