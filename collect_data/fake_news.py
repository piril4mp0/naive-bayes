import requests
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

def scrape_aosfatos(query: str, year: int, pages: int) -> pd.DataFrame:
    """Scrapes fake news from Aos Fatos."""
    # Pattern: https://www.aosfatos.org/noticias/?q=COVID-19&page=1&ano=2020
    base_url = f"https://www.aosfatos.org/noticias/?q={query}&ano={year}&page="
    scraped_data = []

    for p in range(1, pages + 1):
        current_url = f"{base_url}{p}"
        try:
            res = requests.get(current_url, timeout=10)
            if res.status_code == 404:
                print(f"Page {p} not found (404). Stopping.")
                break
            res.raise_for_status()
            soup = BeautifulSoup(res.text, 'html.parser')

            grid = soup.find(class_='grid')
            if not grid:
                print(f"No grid found on page {p}. Stopping.")
                break

            items_on_page = 0

            for div in grid.find_all('div', recursive=False):
                a = div.find('a', class_='absolute top-0 right-0 bottom-0 left-0 z-1 bg-transparent')
                inner = div.find('div', class_='mb-3 group-hover:bg-black overflow-hidden relative')

                if a and inner and inner.find('span', class_='bg-hachura absolute size-full flex items-center justify-center gap-1 rounded-default outline-default'):
                    title = a.get('title')
                    if title:
                        scraped_data.append({"news_title": title, "isReal": False})
        except requests.RequestException as e:
            print(f"Error {current_url}: {e}")

    return pd.DataFrame(scraped_data)

if __name__ == "__main__":
    scrape_aosfatos(query="extraterrestres", year=2026, pages=18)
