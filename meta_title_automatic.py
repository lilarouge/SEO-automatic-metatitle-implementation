import re
import pandas as pd
import requests
from bs4 import BeautifulSoup
from openai import OpenAI
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google.oauth2 import service_account
from googleapiclient.discovery import build, Resource
from datetime import datetime

# OpenAI API Key
client = OpenAI(api_key= "enter your API key")
# Initialize the Sentence-BERT model
model = SentenceTransformer("all-MiniLM-L6-v2")
# Read URLs from the Excel file
input_file = "urls_final.xlsx"
df = pd.read_excel(input_file)

API_SERVICE_NAME = "webmasters"
API_VERSION = "v3"
SCOPE = ["https://www.googleapis.com/auth/webmasters.readonly"]

def auth_using_key_file(key_filepath: str) -> Resource:
    """Authenticate using a service account key file saved locally."""
    credentials = service_account.Credentials.from_service_account_file(
        key_filepath, scopes=SCOPE
    )
    service = build(API_SERVICE_NAME, API_VERSION, credentials=credentials)
    return service

# Filepath for the service account key
KEY_FILE = "credentials.json"

# Authenticate session
service = auth_using_key_file(key_filepath=KEY_FILE)

# Your domain name
DOMAIN = "https://www.yourdomain.com"

def query_top_query(client: Resource, url: str) -> str:
    """Query the top search query for a specific page URL."""
    payload = {
        "startDate": "2025-01-31",
        "endDate": datetime.now().strftime("%Y-%m-%d"),
        "dimensions": ["query"],
        "dimensionFilterGroups": [
            {
                "filters": [
                    {
                        "dimension": "page",
                        "operator": "equals",
                        "expression": url
                    }
                ]
            }
        ],
        "rowLimit": 20
    }

    response = client.searchanalytics().query(siteUrl=DOMAIN, body=payload).execute()

    if "rows" in response and response["rows"]:
        # Sort the queries first by clicks, then by impressions
        rows = response["rows"]
        
        # Sort by clicks first
        rows_sorted_by_clicks = sorted(rows, key=lambda x: x.get("clicks", 0), reverse=True)

        # If clicks are less than 20, sort by impressions
        if rows_sorted_by_clicks[0].get("clicks", 0) < 20:
            rows_sorted_by_clicks = sorted(rows, key=lambda x: x.get("impressions", 0), reverse=True)

        # Get the top query
        top_query = rows_sorted_by_clicks[0]["keys"][0]

        for row in rows_sorted_by_clicks:
            top_query = row["keys"][0].lower()  # Convert to lowercase for case-insensitive comparison
            if "atera" not in top_query:  # Ensure the query doesn't contain 'Atera' or 'atera'
                cleaned_query = re.sub(r'[^a-zA-Z0-9\s]', '', top_query).strip()
                return cleaned_query  # Return the cleaned and stripped query
        
        # If no valid queries found (all contain 'Atera')
        return "No valid query found"  # Or handle as needed

    return "No query found"


# Fetch the top query for each URL
df["query"] = df["Address"].apply(lambda url: query_top_query(service, url))
# Save the updated DataFrame back to the same Excel file

input_file = "urls1.xlsx"
df.to_excel(input_file, index=False)

def fetch_article_content(url):
    """Scrape content from a given URL to generate text."""
    try:
        response = requests.get(url)
        if response.status_code != 200:
            print(f"Error {response.status_code} for URL: {url}")
            return "Error fetching content"

        title_content_raw = response.text

        title_match = re.search(r'<h1 class="mb-4 mt-0 lg:pr-4 ">(.*?)</h1>', title_content_raw)
        content_match = re.search(r'<div class="pb-14 relative article-content">(.*?)</div>', title_content_raw, re.DOTALL)

        if title_match and content_match:
            title = title_match.group(1).strip().lower()
            article_html = content_match.group(1)

            soup = BeautifulSoup(article_html, "html.parser")
            raw_text = soup.get_text(separator="\n")
            clean_text = re.sub(r"\s+", " ", raw_text).strip().lower()
            return title + "\n" + clean_text
        else:
            return "Missing title or content"
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return "Error fetching content"
# Ensure the columns are correctly named in the Excel file
if 'Address' not in df.columns or 'Title' not in df.columns:
    raise ValueError("Excel file must contain columns named 'Address' and 'Title'.")

# List to store embeddings for all URLs and Titles
url_embeddings = []
title_embeddings = []

# Iterate over all rows, fetch the content, and embed both URL content and Title
for idx, row in df.iterrows():
    url = row['Address']  # Using 'Address' as per the requirement
    title = row['Title']
    print(f"Processing URL: {url}")

    # Fetch content and embed it
    content = fetch_article_content(url)
    df.at[idx, 'Content'] = content  

    if content:
        # Embed the full article content
        content_embedding = model.encode([content])  # Embed the full content
        url_embeddings.append(content_embedding[0])  # Append the first (and only) embedding
    else:
        url_embeddings.append(None)
    
    # Embed the title
    if title:
        title_embedding = model.encode([title])  # Embed the title text
        title_embeddings.append(title_embedding[0])  # Append the first (and only) embedding
    else:
        title_embeddings.append(None)

# Add the embeddings as new columns to the DataFrame
df['Embeddings'] = url_embeddings
df['Title Embedding'] = title_embeddings





def calculate_similarity(new_title, content_embedding):
    """Compute similarity between a title and content embedding."""
    title_embedding = model.encode([new_title])[0]
    similarity = cosine_similarity([content_embedding], [title_embedding])[0][0]
    return similarity

def generate_alternative_titles(title, query, content_embedding, content):
    """Generate 200 alternative SEO-friendly titles in 4 batches with varying temperatures and select the best one."""
    all_alternative_titles = []
    temperatures = [0.2, 0.4, 0.6, 0.9]
    titles_per_batch = 50
    
    for temp in temperatures:
        prompt = (
            f"You're an SEO expert. Based on the blog post titled {title}, and the full article content below, generate {titles_per_batch} concise and engaging SEO meta titles that include the exact phrase {query}. Rules: Each title must be under 60 characters. Keep the tone consistent with the original. Avoid repetition or vague phrases. Make each title unique and contextually relevant to the article. Prioritize clarity and keyword intent. Here are examples of great SEO titles: - Original: Best 12 IT Monitoring Software for 2025. Query: ai helpdesk, Alternative: 11 best AI helpdesk sofwares for customer support. Content:{content}"
        )

        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=1500,
            temperature=temp,
        )
        
        # Extract and clean titles
        batch_titles_raw = response.choices[0].message.content
        batch_titles = [t.strip("- ").strip() for t in batch_titles_raw.strip().split("\n") if t.strip()]
        all_alternative_titles.extend(batch_titles)

    # Calculate similarity scores for all 200 titles
    title_similarities = [(t, calculate_similarity(t, content_embedding)) for t in all_alternative_titles]

    # Select the title with the highest similarity score
    best_title, best_similarity = max(title_similarities, key=lambda x: x[1])

    return best_title, best_similarity
def interact_with_content():
    while True:
        print("\nChoose a title:")
        for idx, title in enumerate(df['Title']):
            print(f"{idx + 1}. {title}")

        try:
            selected_index = int(input("Enter the title number (or 0 to exit): ")) - 1
            if selected_index == -1:
                print("Exiting program.")
                break

            if selected_index < 0 or selected_index >= len(df):
                print("Invalid selection. Try again.")
                continue

            selected_row = df.iloc[selected_index]
            title, url, query = selected_row['Title'], selected_row['Address'], selected_row['query']
            content_embedding = selected_row['Embeddings']
            content = selected_row['Content']

            print(f"\nSelected: '{title}' from {url}")
            print(f"Using primary search query: {query}")

            # Calculate similarity of original title
            original_similarity = calculate_similarity(title, content_embedding)
            print(f"\nOriginal Title Similarity: {original_similarity:.4f}")

            # Ask user for manual or auto generation
            mode = input("\nDo you want to (1) input a new title manually or (2) auto-generate titles? Enter 1 or 2: ")

            if mode == "1":
                manual_title = input("Enter your new title: ").strip()
                manual_similarity = calculate_similarity(manual_title, content_embedding)
                print(f"\nManual Title Similarity: {manual_similarity:.4f}")
                # Optionally store it
                save = input("Do you want to save this manual title? (y/n): ").strip().lower()
                if save == "y":
                    df.loc[selected_index, 'Best Alternative Title'] = manual_title
                    df.to_excel(input_file, index=False)
                    print("\nManual title saved to the Excel file!")

            elif mode == "2":
                print("\nGenerating 200 alternative titles...\n")
                best_title, best_similarity = generate_alternative_titles(title, query, content_embedding, content)

                print(f"\nBest Alternative Title: '{best_title}'")
                print(f"Similarity Score: {best_similarity:.4f}")

                df.loc[selected_index, 'Best Alternative Title'] = best_title
                df.to_excel(input_file, index=False)
                print("\nBest alternative title saved to the Excel file!")

            else:
                print("Invalid selection. Skipping...")

        except ValueError:
            print("Invalid input. Please enter a number.")

# Run the interaction
interact_with_content()

