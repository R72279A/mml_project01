#!/usr/bin/env python3
"""
consolidated_scraper.py

Downloads HTML pages from a given list of URLs, saves them locally (one .html file per URL),
parses all local .html files in the directory, detects the source (commonfloor, magicbricks),
extracts structured property data using BeautifulSoup, consolidates into a pandas DataFrame,
cleans the data (price → numeric, area → sqft, bhk → int),
adds a date_scraped column,
and writes consolidated_properties_clean.csv for ML use.
"""

from __future__ import annotations
import os
import re
import sys
import glob
import time
from typing import Dict, List
from urllib.parse import urlparse
from datetime import datetime

import requests
from bs4 import BeautifulSoup
import pandas as pd


# --- Input URLs (user-provided) ---
URLS = [
    "https://www.commonfloor.com/cynosure-sunny-groves-bangalore/povp-u4i7o8?ad_id=551499&sv=8446422",
    "https://www.commonfloor.com/g-square-the-nest-trichy/povp-zs7sd7?ad_id=551570&sv=2819493",
    "https://www.commonfloor.com/sukhwani-kingsley-pune/povp-8vfhug?ad_id=551331&sv=5837924",
    "https://www.commonfloor.com/sukhwani-kingsley-pune/povp-8vfhug?ad_id=551331&sv=5837925",
    "https://housing.com/in/buy/searches/E103go6",
    "https://www.magicbricks.com/property-for-sale/residential-real-estate?bedroom=2,3&proptype=Multistorey-Apartment,Builder-Floor-Apartment,Penthouse,Studio-Apartment,Residential-House,Villa&cityName=Delhi-NCR",
    "https://www.99acres.com/search/property/buy/delhi-ncr?city=1&preference=S&area_unit=1&res_com=R",
]


# --- Utilities ---
def safe_filename_from_url(url: str, index: int) -> str:
    parsed = urlparse(url)
    domain = parsed.netloc.replace("www.", "")
    path_fragment = parsed.path.strip("/").replace("/", "-")
    query_fragment = parsed.query.split("&")[0] if parsed.query else ""
    fragments = [domain, path_fragment or "root"]
    if query_fragment:
        fragments.append(re.sub(r'[^0-9a-zA-Z_-]', '', query_fragment)[:40])
    filename = "_".join([f for f in fragments if f]).strip("_")
    filename = f"{filename}_{index}.html"
    filename = re.sub(r'[^0-9A-Za-z._-]', "_", filename)
    return filename


# --- HTML Download ---
def download_html_files(urls: List[str], dest_dir: str = ".") -> List[str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
        )
    }
    saved_files = []
    os.makedirs(dest_dir, exist_ok=True)

    for i, url in enumerate(urls, start=1):
        filename = safe_filename_from_url(url, i)
        filepath = os.path.join(dest_dir, filename)
        try:
            print(f"Downloading [{i}/{len(urls)}]: {url}")
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(resp.text)
            saved_files.append(filepath)
            print(f"Saved -> {filepath}")
            time.sleep(0.5)  # polite pause
        except requests.RequestException as e:
            print(f"Failed to download {url}: {e}", file=sys.stderr)
        except OSError as e:
            print(f"Failed to save {url} to {filepath}: {e}", file=sys.stderr)

    return saved_files


# --- Extraction functions ---
def extract_commonfloor_data(listing_soup: BeautifulSoup) -> Dict:
    data: Dict = {"source": "commonfloor"}
    try:
        title_node = listing_soup.select_one("h1, .pro_title, .property-title")
        data["title"] = title_node.get_text(strip=True) if title_node else None
    except Exception:
        data["title"] = None

    try:
        price_node = listing_soup.select_one(".price, .prop-price, .property-price, span[itemprop='price']")
        data["price"] = price_node.get_text(strip=True) if price_node else None
    except Exception:
        data["price"] = None

    try:
        area_node = listing_soup.find(text=re.compile(r"sq\.? ?ft|sqft|sq m|sqm|Area", re.I))
        if area_node:
            parent = area_node.parent
            data["area"] = parent.get_text(" ", strip=True)
        else:
            area_node2 = listing_soup.select_one(".area, .prop-arealength")
            data["area"] = area_node2.get_text(strip=True) if area_node2 else None
    except Exception:
        data["area"] = None

    try:
        bhk_match = listing_soup.find(text=re.compile(r"\b[1-9]\s*BHK\b", re.I))
        data["bhk"] = bhk_match.strip() if bhk_match else None
    except Exception:
        data["bhk"] = None

    try:
        loc_node = listing_soup.select_one(".locality, .address, .loc")
        data["locality"] = loc_node.get_text(strip=True) if loc_node else None
    except Exception:
        data["locality"] = None

    try:
        desc_node = listing_soup.select_one(".description, .prop-desc, #description")
        data["description"] = desc_node.get_text(" ", strip=True) if desc_node else None
    except Exception:
        data["description"] = None

    try:
        agent_node = listing_soup.select_one(".agent-name, .posted-by, .seller-name")
        data["posted_by"] = agent_node.get_text(strip=True) if agent_node else None
    except Exception:
        data["posted_by"] = None

    try:
        link_node = listing_soup.find("link", rel="canonical")
        if link_node and link_node.get("href"):
            data["url"] = link_node["href"]
        else:
            og = listing_soup.find("meta", property="og:url")
            data["url"] = og["content"] if og and og.get("content") else None
    except Exception:
        data["url"] = None

    return data


def extract_magicbricks_data(listing_soup: BeautifulSoup) -> Dict:
    data: Dict = {"source": "magicbricks"}
    try:
        title_node = listing_soup.select_one(".mb-srp__card__title, .srpTuple__propertyName, h1")
        data["title"] = title_node.get_text(strip=True) if title_node else None
    except Exception:
        data["title"] = None

    try:
        price_node = listing_soup.select_one(".srpTuple__price, .mb-srp__card__price, .price")
        data["price"] = price_node.get_text(strip=True) if price_node else None
    except Exception:
        data["price"] = None

    try:
        area_bhk_node = listing_soup.select_one(".srpTuple__meta, .propTuple__meta")
        data["area_bhk"] = area_bhk_node.get_text(" ", strip=True) if area_bhk_node else None
    except Exception:
        data["area_bhk"] = None

    try:
        loc_node = listing_soup.select_one(".srpTuple__location, .locality, .city")
        data["locality"] = loc_node.get_text(strip=True) if loc_node else None
    except Exception:
        data["locality"] = None

    try:
        desc_node = listing_soup.select_one(".propTuple__desc, .srpTuple__desc, .description")
        data["description"] = desc_node.get_text(" ", strip=True) if desc_node else None
    except Exception:
        data["description"] = None

    try:
        link_node = listing_soup.find("link", rel="canonical")
        if link_node and link_node.get("href"):
            data["url"] = link_node["href"]
        else:
            og = listing_soup.find("meta", property="og:url")
            data["url"] = og["content"] if og and og.get("content") else None
    except Exception:
        data["url"] = None

    return data


# --- Cleaning helpers ---
def parse_price_to_number(s: str):
    if pd.isna(s):
        return None
    s = str(s).replace(",", "").strip()
    m = re.search(r'([0-9]*\.?[0-9]+)\s*[Cc]r', s)
    if m:
        return float(m.group(1)) * 1e7
    m = re.search(r'([0-9]*\.?[0-9]+)\s*[Ll]', s)
    if m:
        return float(m.group(1)) * 1e5
    digits = re.findall(r'\d+', s)
    if digits:
        try:
            return float("".join(digits))
        except:
            return None
    return None


def parse_area_to_sqft(s: str):
    if pd.isna(s):
        return None
    s = str(s).replace(",", "").lower()
    m_sqft = re.search(r'([0-9]*\.?[0-9]+)\s*(sq\.?ft|sqft|ft2)', s)
    if m_sqft:
        return float(m_sqft.group(1))
    m_sqm = re.search(r'([0-9]*\.?[0-9]+)\s*(sq\.?m|sqm|m2)', s)
    if m_sqm:
        return float(m_sqm.group(1)) * 10.7639
    digits = re.findall(r'[0-9]*\.?[0-9]+', s)
    if digits:
        return float(digits[0])
    return None


def extract_bhk_num(s: str):
    if pd.isna(s):
        return None
    s = str(s)
    m = re.search(r'([1-9])\s*BHK', s, re.I)
    if m:
        return int(m.group(1))
    return None


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df['price_num'] = df['price'].apply(parse_price_to_number)
    df['area_sqft'] = df['area'].apply(parse_area_to_sqft)
    df['bhk_num'] = df['bhk'].apply(extract_bhk_num)

    df = df[df['price_num'].notna()].copy()

    df['price_per_sqft'] = df.apply(
        lambda x: x['price_num'] / x['area_sqft']
        if pd.notna(x['price_num']) and pd.notna(x['area_sqft']) and x['area_sqft'] > 0
        else None,
        axis=1,
    )

    # Add timestamp
    df['date_scraped'] = datetime.now().strftime("%Y-%m-%d")

    return df


# --- Main processing logic ---
def process_html_file(filepath: str) -> List[Dict]:
    print(f"Processing {filepath}...")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            html = f.read()
    except OSError as e:
        print(f"Failed to open {filepath}: {e}", file=sys.stderr)
        return []

    soup = BeautifulSoup(html, "html.parser")
    filename_lower = os.path.basename(filepath).lower()
    extracted: List[Dict] = []

    if "commonfloor" in filename_lower or "commonfloor" in html.lower():
        listing_containers = soup.select(".cf-item, .listing, .property-detail, body")
        if not listing_containers:
            listing_containers = [soup]
        for container in listing_containers:
            try:
                data = extract_commonfloor_data(container)
                data["source_file"] = filepath
                extracted.append(data)
            except Exception as e:
                print(f"Error extracting commonfloor data from {filepath}: {e}", file=sys.stderr)

    elif "magicbricks" in filename_lower or "magicbricks" in html.lower():
        listing_containers = soup.select(".mb-srp__card, .srpTuple, .propertyCard, .srp-card, body")
        if not listing_containers:
            listing_containers = [soup]
        for container in listing_containers:
            try:
                data = extract_magicbricks_data(container)
                data["source_file"] = filepath
                extracted.append(data)
            except Exception as e:
                print(f"Error extracting magicbricks data from {filepath}: {e}", file=sys.stderr)

    else:
        try:
            generic_data = {"source": "unknown", "source_file": filepath}
            title_node = soup.find("title")
            generic_data["title"] = title_node.get_text(strip=True) if title_node else None
            og_url = soup.find("meta", property="og:url")
            generic_data["url"] = og_url["content"] if og_url and og_url.get("content") else None
            price_text = soup.find(text=re.compile(r"₹|Rs\.|INR|per month|price", re.I))
            generic_data["price"] = price_text.strip() if price_text else None
            extracted.append(generic_data)
            print(f"Unknown source for {filepath}. Saved generic fields.")
        except Exception as e:
            print(f"Failed to extract generic data from {filepath}: {e}", file=sys.stderr)

    return extracted


def main() -> None:
    print("Starting download of provided URLs...")
    download_html_files(URLS, dest_dir=".")

    html_files = glob.glob("*.html")
    print(f"Found {len(html_files)} .html files to process.")

    all_properties_data: List[Dict] = []
    for filepath in sorted(html_files):
        extracted = process_html_file(filepath)
        if extracted:
            all_properties_data.extend(extracted)

    if not all_properties_data:
        print("No property data extracted. Exiting.")
        return

    df = pd.DataFrame(all_properties_data)

    # Clean for ML
    df = clean_dataframe(df)

    output_csv = "consolidated_properties_clean.csv"
    try:
        df.to_csv(output_csv, index=False, encoding="utf-8")
        print(f"Saved cleaned CSV -> {output_csv}")
    except Exception as e:
        print(f"Failed to save CSV {output_csv}: {e}", file=sys.stderr)
        return

    print(f"Extracted {len(df)} usable properties and saved to {output_csv}")


if __name__ == "__main__":
    main()
