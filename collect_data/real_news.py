import requests
from bs4 import BeautifulSoup
import pandas as pd

def scrape_cnn_trump(max_results: int = 150, target_year: str = "2025") -> pd.DataFrame:
    """Scrapes real news titles about Trump from CNN Brasil filtered by year."""
    base_url = "https://www.cnnbrasil.com.br/tudo-sobre/donald-trump/"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
    
    titles = []
    page = 1
    
    print(f"Scraping real news from CNN Brasil for year {target_year}...")
    while len(titles) < max_results:
        url = f"{base_url}pagina/{page}/" if page > 1 else base_url
        try:
            res = requests.get(url, headers=headers, timeout=10)
            if res.status_code != 200:
                break
                
            soup = BeautifulSoup(res.text, 'html.parser')
            # Each news item is usually inside an 'li' or 'figure' containing both 'h2' and 'time'
            articles = soup.find_all(['li', 'figure'])
            
            found_in_page = 0
            for article in articles:
                h2 = article.find('h2')
                time_tag = article.find('time')
                
                if h2 and time_tag:
                    title = h2.text.strip()
                    # Check if the date contains the target year (e.g., "22/05/2025")
                    date_text = time_tag.text.strip()
                    
                    if target_year in date_text:
                        if not any(t["news_title"] == title for t in titles):
                            titles.append({"news_title": title, "isReal": True})
                            found_in_page += 1
                            if len(titles) >= max_results:
                                break
                    # If we find years older than target, we might want to stop, 
                    # but pages aren't always strictly sorted across all categories
            
            # If a page has NO articles from the target year and we are deep in pagination, 
            # it might be time to stop.
            if page > 5 and found_in_page == 0:
                print(f"No more articles found for {target_year} on page {page}. Stopping.")
                break
                
            page += 1
        except Exception as e:
            print(f"Error scraping CNN page {page}: {e}")
            break
            
    print(f"Collected {len(titles)} real news titles for {target_year}.")
    return pd.DataFrame(titles)
