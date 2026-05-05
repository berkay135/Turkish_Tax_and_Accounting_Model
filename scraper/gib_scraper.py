import requests
import time
import json
import logging
import random
from bs4 import BeautifulSoup
from fake_useragent import UserAgent

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GibScraper:
    def __init__(self, base_url, delay_range=(2, 5)):
        """
        Initializes the GibScraper.
        
        :param base_url: The base URL of the site to scrape (e.g., GIB özelge search page)
        :param delay_range: A tuple specifying the minimum and maximum sleep time between requests in seconds.
        """
        self.base_url = base_url
        self.delay_range = delay_range
        self.ua = UserAgent()
        self.session = requests.Session()
    
    def _get_headers(self):
        """Generates random headers to avoid detection."""
        return {
            'User-Agent': self.ua.random,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'tr-TR,tr;q=0.8,en-US;q=0.5,en;q=0.3',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Cache-Control': 'max-age=0',
        }

    def _wait(self):
        """Applies a random delay to prevent rate limiting."""
        delay = random.uniform(*self.delay_range)
        logger.debug(f"Sleeping for {delay:.2f} seconds...")
        time.sleep(delay)

    def fetch_api(self, url, method="GET", payload=None, params=None):
        """Fetches a JSON response from an API endpoint with rotating headers and delays."""
        self._wait()
        headers = self._get_headers()
        headers['Accept'] = 'application/json, text/plain, */*'
        
        try:
            if method.upper() == "POST":
                response = self.session.post(url, headers=headers, json=payload, params=params, timeout=15)
            else:
                response = self.session.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching API {url}: {e}")
            return None

    def parse_ruling_json(self, container):
        """
        Parses a single ruling (özelge) directly from the GİB API JSON container.
        """
        if not container:
            return None
            
        try:
            # Extract raw HTML description and convert to clean text
            raw_html = container.get('description', '')
            soup = BeautifulSoup(raw_html, 'lxml')
            
            # Remove empty paragraphs or unwanted tags if needed
            text_content = soup.get_text(separator='\n', strip=True)
            
            # Build the clean structured data
            ruling_data = {
                'id': container.get('id'),
                'title': container.get('title', '').strip() if container.get('title') else '',
                'date': container.get('ozelgeTarih', '').split('T')[0] if container.get('ozelgeTarih') else '',
                'number': container.get('ozelgeNo', '').strip() if container.get('ozelgeNo') else '',
                'law_number': container.get('kanunNo', '').strip() if container.get('kanunNo') else '',
                'law_title': container.get('kanunTitle', '').strip() if container.get('kanunTitle') else '',
                'content': text_content,
                'url': container.get('siteLink', '')
            }

            return ruling_data
        except Exception as e:
            logger.error(f"Error parsing JSON ruling: {e}")
            return None

    def scrape(self):
        """
        Main scraping loop.
        """
        logger.info("Starting GIB scraper for all special rulings...")
        page = 249 # <-- Kaldığı yerden devam etmesi için burayı değiştirdim. 
        size = 50
        
        # Kaldığı yeri hafızaya alıp üzerine eklemesi için dosyayı okuyalım:
        all_rulings = []
        try:
            with open("tum_ozelgeler.json", "r", encoding="utf-8") as f:
                all_rulings = json.load(f)
            logger.info(f"Mevcut {len(all_rulings)} özelge yüklendi, indirmeye qkaldığı {page}. sayfadan devam ediliyor...")
        except FileNotFoundError:
            logger.info("Mevcut veri bulunamadı, sıfırdan başlanıyor.")
            pass
        except Exception as e:
            logger.error(f"Eski veriyi okurken hata: {e}")

        while True:
            logger.info(f"Fetching page {page}...")
            url = f"https://gib.gov.tr/api/gibportal/mevzuat/ozelge/list?page={page}&size={size}&sortFieldName=ozelgeTarih&sortType=DESC"
            
            # Fetch the page using POST since GET returned 405 Method Not Allowed
            response_json = self.fetch_api(url, method="POST", payload={})
            
            if not response_json or 'resultContainer' not in response_json:
                logger.error("Failed to retrieve valid JSON or resultContainer is missing. Stopping.")
                break
                
            content_list = response_json['resultContainer'].get('content', [])
            
            if not content_list:
                logger.info("No more content found. Scraping finished.")
                break
                
            for item in content_list:
                parsed_data = self.parse_ruling_json(item)
                if parsed_data:
                    all_rulings.append(parsed_data)
            
            # Her sayfa çekiminden sonra json'a yedekle (program çökse dahi o ana kadarki veriler kalır)
            output_file = "tum_ozelgeler.json"
            try:
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(all_rulings, f, ensure_ascii=False, indent=4)
                logger.info(f"Yedeklendi: Toplam {len(all_rulings)} özelge -> {output_file}")
            except Exception as e:
                logger.error(f"Error saving to json: {e}")

            # Sleep logic is already inside fetch_api
            page += 1
            
            # Temporarily slice or stop to not overload (You can remove this break in production)
            # if page > 2:
            #     break
            
        logger.info("Scraping finished. All data is saved.")

if __name__ == "__main__":
    scraper = GibScraper(base_url="https://gib.gov.tr") 
    scraper.scrape()
