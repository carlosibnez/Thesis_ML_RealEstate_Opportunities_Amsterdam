import json
import logging
import re
import time
from datetime import datetime
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

from config.constants import (
    FLOOR_MAPPING,
    ENERGY_LABELS,
    AMSTERDAM_NEIGHBORHOODS
)

logger = logging.getLogger(__name__)

# Extraction helper functions

def extract_price(soup: BeautifulSoup) -> Optional[int]:
    """Extract the property's sale price"""
    try:
        price_dd = soup.find("dt", string=re.compile(r'Vraagprijs|Asking price|Koopprijs', re.I))
        if price_dd:
            price_value = price_dd.find_next_sibling("dd")
            if price_value:
                price_text = price_value.get_text(strip=True)
                price_match = re.search(r'€\s*([\d.,]+)', price_text)
                if price_match:
                    price_str = price_match.group(1).replace('.', '').replace(',', '')
                    return int(price_str)
    except Exception:
        pass
    return None


def extract_year_built(soup: BeautifulSoup) -> Optional[int]:
    """Extract the year built"""
    try:
        year_dd = soup.find("dt", string=re.compile(r'Bouwjaar|Year built|Year of construction', re.I))
        if year_dd:
            year_value = year_dd.find_next_sibling("dd")
            if year_value:
                year_text = year_value.get_text(strip=True)
                year_match = re.search(r'(\d{4})', year_text)
                if year_match:
                    year = int(year_match.group(1))
                    if 1600 <= year <= datetime.now().year:
                        return year
    except Exception:
        pass
    return None


def extract_living_area(soup: BeautifulSoup) -> Optional[int]:
    """Extract living area in square meters (m²)"""
    try:
        area_dd = soup.find("dt", string=re.compile(r'Woonoppervlakte|Living area|Gebruiksoppervlakte', re.I))
        if area_dd:
            area_value = area_dd.find_next_sibling("dd")
            if area_value:
                area_text = area_value.get_text(strip=True)
                area_match = re.search(r'(\d+)', area_text)
                if area_match:
                    return int(area_match.group(1))
    except Exception:
        pass
    return None


def extract_rooms(soup: BeautifulSoup) -> Dict[str, Optional[int]]:
    """Extract number of rooms and bedrooms"""
    result = {'rooms': None, 'bedrooms': None}

    # Try from dt/dd
    try:
        rooms_dd = soup.find("dt", string=re.compile(r'Aantal kamers|Number of rooms|Kamers', re.I))
        if rooms_dd:
            rooms_value = rooms_dd.find_next_sibling("dd")
            if rooms_value:
                rooms_text = rooms_value.get_text(strip=True)
                rooms_match = re.search(r'(\d+)\s*(?:kamer|room)', rooms_text, re.I)
                bedrooms_match = re.search(r'(\d+)\s*(?:slaapkamer|bedroom)', rooms_text, re.I)
                
                if rooms_match:
                    result['rooms'] = int(rooms_match.group(1))
                if bedrooms_match:
                    result['bedrooms'] = int(bedrooms_match.group(1))
    except Exception:
        pass
    
    # Rooms fallback
    if result['rooms'] is None:
        try:
            rooms_pattern = re.compile(r'(\d+)\s*(?:kamer|room)', re.IGNORECASE)
            rooms_matches = rooms_pattern.findall(soup.get_text())
            if rooms_matches:
                rooms_val = int(rooms_matches[0])
                if 1 <= rooms_val <= 20:
                    result['rooms'] = rooms_val
        except Exception:
            pass
    
    # Bedrooms fallback
    if result['bedrooms'] is None:
        try:
            bed_pattern = re.compile(r'(\d+)\s*(?:slaapkamer|bedroom)', re.IGNORECASE)
            bed_matches = bed_pattern.findall(soup.get_text())
            if bed_matches:
                bed_val = int(bed_matches[0])
                if 0 <= bed_val <= 15:
                    result['bedrooms'] = bed_val
        except Exception:
            pass
    
    return result


def extract_floor(soup: BeautifulSoup) -> Optional[int]:
    """
    Extract floor number from the 'Located at' field (Gelegen op).

    Funda uses the "Located at" field with values like "2nd floor", "1st floor", etc.
    """
    try:
        # Look for the "Located at" field (current Funda format)
        floor_dd = soup.find("dt", string=re.compile(r'Located at|Gelegen op|Verdieping|Floor', re.I))
        if floor_dd:
            floor_value = floor_dd.find_next_sibling("dd")
            if floor_value:
                floor_text = floor_value.get_text(strip=True).lower()

                # Extract number from the format "2nd floor", "1st floor", etc.
                floor_match = re.search(r'(\d+)(?:st|nd|rd|th)?\s*floor', floor_text, re.I)
                if floor_match:
                    return int(floor_match.group(1))

                # Ground floor → 0
                if 'ground' in floor_text:
                    return 0

                # Fallback: look in the existing Dutch mapping
                for key, value in FLOOR_MAPPING.items():
                    if key in floor_text:
                        return value

                # Last attempt: look for a direct number
                floor_num_match = re.search(r'(\d+)', floor_text)
                if floor_num_match:
                    return int(floor_num_match.group(1))
    except Exception as e:
        logger.warning(f"Error extracting floor: {e}")
    return None


def extract_energy_label(soup: BeautifulSoup) -> Optional[str]:
    """Extract the energy label"""
    try:
        energy_dd = soup.find("dt", string=re.compile(r'Energielabel|Energy label', re.I))
        if energy_dd:
            energy_value = energy_dd.find_next_sibling("dd")
            if energy_value:
                energy_text = energy_value.get_text(strip=True).upper()
                for label in ENERGY_LABELS:
                    if label in energy_text:
                        return label
    except Exception:
        pass
    return None


def extract_bathrooms(soup: BeautifulSoup) -> Optional[int]:
    """Extract the number of bathrooms"""
    try:
        bath_dd = soup.find("dt", string=re.compile(r'Aantal badkamers|Number of bathrooms|Badkamer', re.I))
        if bath_dd:
            bath_value = bath_dd.find_next_sibling("dd")
            if bath_value:
                bath_text = bath_value.get_text(strip=True)
                bath_match = re.search(r'(\d+)', bath_text)
                if bath_match:
                    return int(bath_match.group(1))
    except Exception:
        pass
    
    # Fallback
    try:
        bath_pattern = re.compile(r'(\d+)\s*(?:badkamer|bathroom)', re.IGNORECASE)
        bath_matches = bath_pattern.findall(soup.get_text())
        if bath_matches:
            bath_val = int(bath_matches[0])
            if 0 <= bath_val <= 10:
                return bath_val
    except Exception:
        pass
    
    return None


def extract_from_json_ld(soup: BeautifulSoup) -> Dict:
    """Extract data from structured JSON-LD"""
    data = {}
    
    try:
        script_tag = soup.find("script", {"type": "application/ld+json"})
        if script_tag and script_tag.string:
            json_ld_data = json.loads(script_tag.string)
            
            if 'name' in json_ld_data:
                data['title'] = json_ld_data['name']
            
            if 'description' in json_ld_data:
                data['description'] = json_ld_data['description'][:1000]
            
            if 'address' in json_ld_data:
                addr = json_ld_data['address']
                data['address'] = addr.get('streetAddress', '')
                data['city'] = addr.get('addressLocality', 'Amsterdam')
                data['zip_code'] = addr.get('postalCode', '')
            
            if 'offers' in json_ld_data:
                offers = json_ld_data['offers']
                try:
                    data['price'] = int(float(offers.get('price', 0)))
                except (ValueError, TypeError):
                    pass
    except Exception:
        pass
    
    return data


def extract_from_html_fallback(soup: BeautifulSoup, data: Dict) -> Dict:
    """Extract missing fields directly from HTML as a fallback"""

    # Title
    if 'title' not in data or not data['title']:
        title_tag = soup.find('title')
        if title_tag:
            title_text = title_tag.get_text(strip=True)
            title_match = re.search(r'te koop:\s*(.+?)\s*\d{4}\s*[A-Z]{2}', title_text)
            if title_match:
                data['title'] = title_match.group(1).strip()
            else:
                data['title'] = title_text.split('|')[0].strip()
        else:
            h1 = soup.find('h1')
            data['title'] = h1.text.strip() if h1 else "No title"

    # Postal code
    if 'zip_code' not in data or not data['zip_code']:
        title_tag = soup.find('title')
        if title_tag:
            zip_match = re.search(r'(\d{4}\s*[A-Z]{2})', title_tag.get_text())
            if zip_match:
                data['zip_code'] = zip_match.group(1).replace(' ', ' ')
    
    # Address
    if 'address' not in data or not data['address']:
        title_tag = soup.find('title')
        if title_tag:
            title_text = title_tag.get_text(strip=True)
            addr_match = re.search(r'te koop:\s*(.+?)\s*\d{4}', title_text)
            if addr_match:
                data['address'] = addr_match.group(1).strip()
    
    # City
    if 'city' not in data or not data['city']:
        title_tag = soup.find('title')
        if title_tag:
            title_text = title_tag.get_text(strip=True)
            city_match = re.search(r'\d{4}\s*[A-Z]{2}\s*(\w+)', title_text)
            if city_match:
                data['city'] = city_match.group(1).strip()
            else:
                data['city'] = 'Amsterdam'
    
    return data


def extract_coordinates(soup: BeautifulSoup, data: Dict) -> Dict:
    """Extract GPS coordinates from scripts or geocoding"""

    # Try from the page scripts
    scripts = soup.find_all('script')
    for script in scripts:
        script_text = str(script.string) if script.string else ""
        
        lat_patterns = [
            r'"latitude"\s*:\s*(-?\d+\.\d+)',
            r'"lat"\s*:\s*(-?\d+\.\d+)',
            r'lat\s*[:=]\s*(-?\d+\.\d+)',
        ]
        lng_patterns = [
            r'"longitude"\s*:\s*(-?\d+\.\d+)',
            r'"lng"\s*:\s*(-?\d+\.\d+)',
            r'lng\s*[:=]\s*(-?\d+\.\d+)',
        ]
        
        for lat_pattern in lat_patterns:
            lat_match = re.search(lat_pattern, script_text, re.IGNORECASE)
            if lat_match:
                try:
                    lat = float(lat_match.group(1))
                    # Validate that it is in Amsterdam
                    if 52.0 <= lat <= 53.0:
                        data['latitude'] = lat
                        break
                except Exception:
                    pass
        
        for lng_pattern in lng_patterns:
            lng_match = re.search(lng_pattern, script_text, re.IGNORECASE)
            if lng_match:
                try:
                    lng = float(lng_match.group(1))
                    # Validate that it is in Amsterdam
                    if 4.5 <= lng <= 5.5:
                        data['longitude'] = lng
                        break
                except Exception:
                    pass
        
        if 'latitude' in data and 'longitude' in data:
            break
    
    # Geocoding as a fallback
    if ('latitude' not in data or 'longitude' not in data) and data.get('address'):
        data = geocode_address(data)
    
    return data


def geocode_address(data: Dict) -> Dict:
    """Geocode the address using Nominatim (OpenStreetMap)"""
    try:
        logger.info(f"Geocoding: {data.get('address')}")
        address = f"{data['address']}, Amsterdam, Netherlands"
        geocode_url = "https://nominatim.openstreetmap.org/search"
        headers = {'User-Agent': 'FundaScraper/1.0'}
        params = {'q': address, 'format': 'json', 'limit': 1}
        
        response = requests.get(geocode_url, params=params, headers=headers, timeout=5)
        if response.status_code == 200:
            results = response.json()
            if results:
                lat = float(results[0]['lat'])
                lng = float(results[0]['lon'])
                # Validate that it is in Amsterdam
                if 52.0 <= lat <= 53.0 and 4.5 <= lng <= 5.5:
                    data['latitude'] = lat
                    data['longitude'] = lng
                    logger.info(f"Geocoded: ({lat}, {lng})")
        time.sleep(1)  # Rate limiting
    except Exception as e:
        logger.warning(f"Error during geocoding: {e}")
    
    return data


def extract_features(soup: BeautifulSoup) -> Dict:
    """Extract boolean features of the property"""
    full_text = soup.get_text().lower()
    
    return {
        'has_balcony': any(k in full_text for k in ['balcon', 'balcony', 'balkon']),
        'has_garden': any(k in full_text for k in ['garden', 'tuin', 'jardín']),
        'is_furnished': any(k in full_text for k in ['furnished', 'gemeubileerd', 'amueblado']),
        'has_parking': any(k in full_text for k in ['parking', 'parkeren', 'garage', 'garaje']),
    }


def extract_images(soup: BeautifulSoup) -> List[str]:
    """Extract the property's image URLs"""
    images = []

    for img in soup.find_all('img'):
        img_url = img.get('src') or img.get('data-src') or img.get('data-lazy-src')
        if img_url:
            # Filter only relevant images
            if ('funda' in img_url or img_url.startswith('http')) and img_url not in images:
                if not any(skip in img_url.lower() for skip in ['icon', 'logo', 'placeholder']):
                    images.append(img_url)

    return images[:10]  # Limit to 10 images


def extract_description(soup: BeautifulSoup, data: Dict) -> str:
    """Extract the property's text description"""

    # Look in specific description elements
    desc_patterns = [
        soup.find("div", class_=re.compile(r'description|kenmerken|object-description', re.I)),
        soup.find("p", class_=re.compile(r'description', re.I)),
        soup.find("div", {"id": re.compile(r'description', re.I)}),
    ]
    
    for desc_elem in desc_patterns:
        if desc_elem:
            desc_text = desc_elem.get_text(strip=True)
            if len(desc_text) > 50:
                return desc_text[:1000]  # Limit length

    # Fallback: generate a basic description
    return f"{data.get('title', 'Property')} in {data.get('neighborhood', data.get('city', 'Amsterdam'))}"


def determine_property_type(soup: BeautifulSoup, url: str) -> str:
    """Determine property type from URL and content"""
    # Detect from URL
    if '/appartement-' in url:
        return 'apartment'
    elif '/huis-' in url:
        return 'house'

    # Detect from content
    full_text = soup.get_text().lower()
    if 'appartement' in full_text or 'apartment' in full_text:
        return 'apartment'
    elif 'woning' in full_text or 'huis' in full_text or 'house' in full_text:
        return 'house'
    elif 'studio' in full_text:
        return 'studio'
    elif 'kamer' in full_text and 'slaapkamer' not in full_text:
        return 'room'
    
    return 'apartment'  # Default


def map_zip_to_neighborhood(zip_code: str) -> str:
    """Map postal code to an Amsterdam neighborhood"""
    if zip_code:
        zip_prefix = zip_code[:4]  # First 4 digits
        return AMSTERDAM_NEIGHBORHOODS.get(zip_prefix, '')
    return ''


def extract_listed_since(soup: BeautifulSoup) -> Optional[str]:
    """Extract the listing date on the portal"""
    try:
        listed_dd = soup.find("dt", string=re.compile(r'Aangeboden sinds|Listed since', re.I))
        if listed_dd:
            listed_value = listed_dd.find_next_sibling("dd")
            if listed_value:
                return listed_value.get_text(strip=True)
    except Exception:
        pass
    return None


# Main class for extracting Funda data

class PropertyExtractor:
    """
    Unified Funda property extractor.

    Orchestrates all extraction helper functions and applies filters.
    """

    def extract(self, soup: BeautifulSoup, url: str) -> Optional[Dict]:
        """
        Extract complete property information from a Funda page

        Args:
            soup: BeautifulSoup of the detail page
            url: Property URL

        Returns:
            Dictionary with the property data or None if it fails
        """
        try:
            # Initialize base data
            data = {
                'url': url,
                'is_active': True,
                'scraped_at': datetime.now().isoformat()
            }
            
            # Extract structured fields
            price = extract_price(soup)
            if price:
                data['price'] = price
            
            year_built = extract_year_built(soup)
            if year_built:
                data['year_built'] = year_built
            
            living_area = extract_living_area(soup)
            if living_area:
                data['living_area'] = living_area
            
            rooms_data = extract_rooms(soup)
            if rooms_data['rooms']:
                data['rooms'] = rooms_data['rooms']
            if rooms_data['bedrooms']:
                data['bedrooms'] = rooms_data['bedrooms']
            
            floor = extract_floor(soup)
            if floor is not None:
                data['floor'] = floor
            
            energy_label = extract_energy_label(soup)
            if energy_label:
                data['energy_label'] = energy_label
            
            bathrooms = extract_bathrooms(soup)
            if bathrooms:
                data['bathrooms'] = bathrooms
            
            # Extract from structured JSON-LD
            json_ld_data = extract_from_json_ld(soup)
            for key, value in json_ld_data.items():
                if key not in data or not data[key]:
                    data[key] = value

            # HTML fallback for missing fields
            data = extract_from_html_fallback(soup, data)

            # Map postal code to neighborhood
            if 'zip_code' in data:
                neighborhood = map_zip_to_neighborhood(data['zip_code'])
                if neighborhood:
                    data['neighborhood'] = neighborhood

            # Property type
            data['property_type'] = determine_property_type(soup, url)

            # Listing date
            listed_since = extract_listed_since(soup)
            if listed_since:
                data['listed_since'] = listed_since

            # GPS coordinates
            data = extract_coordinates(soup, data)

            # Boolean features
            features = extract_features(soup)
            data.update(features)

            # Images
            data['images'] = extract_images(soup)

            # Description
            if 'description' not in data or not data['description']:
                data['description'] = extract_description(soup, data)

            # Filter only Amsterdam properties
            city = data.get('city', '').strip()
            if city and city.lower() != 'amsterdam':
                logger.warning(f"Skipping property (outside Amsterdam): {city}")
                return None

            data['city'] = 'Amsterdam'

            return data

        except Exception as e:
            logger.error(f"Error extracting data: {e}")
            return None
