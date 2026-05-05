import argparse
import json
import logging
import random
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

try:
    from fake_useragent import UserAgent
except Exception:
    UserAgent = None


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class GibSirkulerScraper:
    def __init__(
        self,
        output_file: str = "tum_sirkulerler.json",
        start_page: int = 0,
        size: int = 50,
        delay_range: tuple[float, float] = (1.0, 2.5),
        max_pages: int | None = None,
    ) -> None:
        self.base_url = "https://gib.gov.tr"
        self.list_url = f"{self.base_url}/api/gibportal/mevzuat/sirkuler/list"
        self.output_file = Path(output_file)
        self.start_page = start_page
        self.size = size
        self.delay_range = delay_range
        self.max_pages = max_pages
        self.session = requests.Session()
        self.ua = UserAgent() if UserAgent else None

    def scrape(self) -> None:
        all_items = self.load_existing()
        seen_ids = {str(item.get("id")) for item in all_items if item.get("id") is not None}

        page = self.start_page
        fetched_pages = 0

        while True:
            if self.max_pages is not None and fetched_pages >= self.max_pages:
                logger.info("Max page limit reached. Stopping.")
                break

            logger.info("Fetching sirkuler page %s", page)
            response_json = self.fetch_page(page)
            if not response_json:
                logger.error("Empty response. Stopping.")
                break

            result = response_json.get("resultContainer") or {}
            content = result.get("content") or []
            if not content:
                logger.info("No more sirkuler content found. Finished.")
                break

            new_count = 0
            for item in content:
                parsed = self.parse_sirkuler_json(item)
                if not parsed:
                    continue
                item_id = str(parsed.get("id"))
                if item_id in seen_ids:
                    continue
                all_items.append(parsed)
                seen_ids.add(item_id)
                new_count += 1

            self.save(all_items)
            logger.info(
                "Page %s saved. New: %s, total: %s -> %s",
                page,
                new_count,
                len(all_items),
                self.output_file,
            )

            page += 1
            fetched_pages += 1

    def fetch_page(self, page: int) -> dict | None:
        self.wait()
        params = {"page": page, "size": self.size}
        try:
            response = self.session.post(
                self.list_url,
                params=params,
                json={},
                headers=self.headers(),
                timeout=30,
            )
            response.raise_for_status()
            response.encoding = "utf-8"
            return response.json()
        except requests.RequestException as exc:
            logger.error("Request error on page %s: %s", page, exc)
            return None
        except ValueError as exc:
            logger.error("JSON parse error on page %s: %s", page, exc)
            return None

    def parse_sirkuler_json(self, container: dict) -> dict | None:
        if not container:
            return None

        try:
            raw_html = container.get("description") or ""
            soup = BeautifulSoup(raw_html, "lxml")
            content = soup.get_text(separator="\n", strip=True)
            file_names = container.get("fileNames") or []

            return {
                "id": container.get("id"),
                "title": clean(container.get("title")),
                "date": date_only(container.get("sirkulerTarih")),
                "number": clean(container.get("sirkulerNo")),
                "law_number": clean(container.get("kanunNo")),
                "law_title": clean(container.get("kanunTitle")),
                "summary": clean(container.get("summary")),
                "content": content,
                "url": clean(container.get("siteLink")),
                "article_references": parse_article_references(container.get("maddeList") or []),
                "file_names": file_names,
                "file_urls": build_file_urls(file_names),
                "html_file_links": self.extract_file_links(raw_html),
                "updated_at": date_only(container.get("updated_at")),
                "created_at": date_only(container.get("ts")),
            }
        except Exception as exc:
            logger.error("Error parsing sirkuler %s: %s", container.get("id"), exc)
            return None

    def load_existing(self) -> list[dict]:
        if not self.output_file.exists():
            logger.info("No existing sirkuler output found. Starting fresh.")
            return []
        try:
            data = json.loads(self.output_file.read_text(encoding="utf-8"))
            logger.info("Loaded %s existing sirkuler records from %s", len(data), self.output_file)
            return data if isinstance(data, list) else []
        except Exception as exc:
            logger.error("Could not read existing output: %s", exc)
            return []

    def save(self, records: list[dict]) -> None:
        self.output_file.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def headers(self) -> dict[str, str]:
        user_agent = self.ua.random if self.ua else (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
        return {
            "User-Agent": user_agent,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.6,en;q=0.4",
            "Content-Type": "application/json",
            "Origin": self.base_url,
            "Referer": f"{self.base_url}/mevzuat/sirkuler",
        }

    def wait(self) -> None:
        time.sleep(random.uniform(*self.delay_range))

    @staticmethod
    def extract_file_links(raw_html: str) -> list[str]:
        soup = BeautifulSoup(raw_html or "", "lxml")
        links = []
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"].strip()
            if "gibportal-file/file/getFile" in href or href.lower().endswith((".pdf", ".doc", ".docx")):
                links.append(href)
        return sorted(set(links))


def parse_article_references(madde_list: list[dict]) -> list[dict]:
    references = []
    for item in madde_list:
        if not isinstance(item, dict):
            continue
        references.append(
            {
                "id": item.get("id"),
                "title": clean(item.get("title")),
                "law_number": clean(item.get("kanunNo")),
                "law_title": clean(item.get("kanunNoTitle") or item.get("kanunTitle")),
            }
        )
    return references


def build_file_urls(file_names: list[str]) -> list[str]:
    urls = []
    for file_name in file_names:
        if not file_name:
            continue
        object_key = quote(str(file_name), safe="/")
        urls.append(f"https://cdn.gib.gov.tr/api/gibportal-file/file/getFile?objectKey={object_key}")
    return urls


def date_only(value: str | None) -> str:
    return str(value or "").split("T")[0]


def clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download GIB sirkuler records page by page.")
    parser.add_argument("--output", default="tum_sirkulerler.json", help="Output JSON file.")
    parser.add_argument("--start-page", type=int, default=0, help="Start page.")
    parser.add_argument("--size", type=int, default=50, help="Records per page.")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional page limit for tests.")
    parser.add_argument("--delay-min", type=float, default=1.0, help="Minimum delay between requests.")
    parser.add_argument("--delay-max", type=float, default=2.5, help="Maximum delay between requests.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    scraper = GibSirkulerScraper(
        output_file=args.output,
        start_page=args.start_page,
        size=args.size,
        delay_range=(args.delay_min, args.delay_max),
        max_pages=args.max_pages,
    )
    scraper.scrape()
