import requests
import pandas as pd
import time

def scrape_g1_covid(max_results: int = 360) -> pd.DataFrame:
    """Scrapes real news descriptions about COVID-19 from G1 Search POST API using relevancy query."""
    url = "https://busca.globo.com/v1/search"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:151.0) Gecko/20100101 Firefox/151.0",
        "Accept": "*/*",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        "Content-Type": "application/json",
        "Referer": "https://g1.globo.com/",
        "X-Tenant-Id": "g1",
        "X-Must-Thumborize": "true",
        "X-Track-Urls": "true",
        "Origin": "https://g1.globo.com",
        "Sec-Fetch-Dest": "empty",
        "Sec-Fetch-Mode": "cors",
        "Sec-Fetch-Site": "same-site",
        "Connection": "keep-alive",
        "TE": "trailers"
    }
    
    titles = []
    offset = 0
    batch_size = 30
    
    print(f"Scraping real news descriptions from G1 Search API (COVID-19, 2020, Relevancy)...")
    
    while len(titles) < max_results:
        payload = [
            {
                "search_profile": "sp_g1_globo_com",
                "query": "g1.info_query_relevancy",
                "params": {
                    "q": "COVID-19",
                    "from": offset,
                    "size": batch_size,
                    "fromDate": "2020-01-01T03:00:00.000Z",
                    "toDate": "2020-12-31T02:59:59.999Z"
                }
            }
        ]
        
        try:
            print(f"Fetching G1 results from offset {offset}...")
            response = requests.post(url, headers=headers, json=payload, timeout=15)
            if response.status_code != 200:
                print(f"Error at offset {offset} (Status: {response.status_code})")
                break
                
            data = response.json()
            if not isinstance(data, list) or not data:
                break
                
            hits = data[0].get('result', {}).get('hits', {}).get('hits', [])
            if not hits:
                print(f"No more hits at offset {offset}.")
                break
                
            for hit in hits:
                source = hit.get('_source', {})
                # Grabbing JUST the description as requested
                description = source.get('description', '').strip()
                
                # Filter out low-quality descriptions
                desc_lower = description.lower()
                if not description: continue
                if len(description) < 30: continue # Too short to be meaningful
                if "saiba mais" in desc_lower: continue
                if "g1.com" in desc_lower or "globo.com" in desc_lower: continue
                if "g1.globo" in desc_lower: continue
                if description.startswith("De acordo com"): # Often video metadata
                    if len(description) < 60: continue
                
                if not any(t["news_title"] == description for t in titles):
                    titles.append({"news_title": description, "isReal": True})
                    if len(titles) >= max_results:
                        break
            
            offset += batch_size
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error scraping G1 Search API: {e}")
            break
            
    print(f"Collected {len(titles)} real news descriptions from G1 Search API.")
    return pd.DataFrame(titles)
