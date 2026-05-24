import pandas as pd
from pathlib import Path
from collect_data.fake_news import scrape_aosfatos
from collect_data.real_news import scrape_cnn_trump
from training.train_naive_bayes import train_model, clean_text

def main():
    # 1. Collect Data
    print("--- Starting Data Collection ---")
    year = 2026
    term = "Trump"
    # Fake News
    fake_url = f"https://www.aosfatos.org/noticias/?q={term}&ano={year}&page=1"
    df_fake = scrape_aosfatos(fake_url, pages=18)
    print(f"Collected {len(df_fake)} fake news records.")
    
    # Real News
    df_real = scrape_cnn_trump(max_results=150)
    
    # Merge and Deduplicate
    df_combined = pd.concat([df_fake, df_real], ignore_index=True)
    df_combined.drop_duplicates(subset=["news_title"], keep="first", inplace=True)
    
    # Apply cleaning before saving to CSV as requested
    print("Cleaning data...")
    df_combined['news_title'] = df_combined['news_title'].apply(clean_text)
    
    # Save complete dataset
    csv_path = Path("data/news.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_combined.to_csv(csv_path, index=False)
    print(f"Saved total of {len(df_combined)} clean records to {csv_path}")
    
    # 2. Train Model
    print("\n--- Starting Model Training ---")
    if csv_path.exists():
        train_model(str(csv_path))
    else:
        print(f"Error: {csv_path} not found. Cannot train model.")

if __name__ == "__main__":
    main()
