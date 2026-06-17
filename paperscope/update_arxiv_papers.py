#!/usr/bin/env python3
"""
arXiv Paper Downloader - Simplified version for downloading papers from arXiv
Downloads first 5 pages (250 papers) from each quantitative finance category
Tracks downloads to avoid duplicates
"""
import arxiv
import time
import logging
import argparse
from pathlib import Path
import sys
from datetime import datetime
import json
import re
from typing import Set


def setup_logging(log_file: Path) -> logging.Logger:
    """Setup logging with file and console handlers"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ],
        force=True
    )
    return logging.getLogger(__name__)


class ArxivDownloader:
    """Download papers from arXiv quantitative finance categories"""

    # All arXiv quantitative finance categories
    CATEGORIES = [
        "q-fin.CP",  # Computational Finance
        "q-fin.EC",  # Economics
        "q-fin.GN",  # General Finance
        "q-fin.MF",  # Mathematical Finance
        "q-fin.PM",  # Portfolio Management
        "q-fin.PR",  # Pricing of Securities
        "q-fin.RM",  # Risk Management
        "q-fin.ST",  # Statistical Finance
        "q-fin.TR",  # Trading and Market Microstructure
    ]

    def __init__(
        self,
        download_dir: str = "./arxiv_papers",
        max_pages: int = 5,
        papers_per_page: int = 50,
        early_stop_threshold: int = 10,
    ):
        """
        Initialize downloader

        Args:
            download_dir: Directory to save PDFs
            max_pages: Maximum pages per category (default: 5)
            papers_per_page: Papers per page (default: 50)
            early_stop_threshold: Skip category after N consecutive existing papers (default: 10)
        """
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(parents=True, exist_ok=True)

        self.max_pages = max_pages
        self.papers_per_page = papers_per_page
        self.max_papers_per_category = max_pages * papers_per_page
        self.early_stop_threshold = early_stop_threshold

        # Setup logging
        self.logger = setup_logging(self.download_dir / "arxiv_download.log")

        # Tracking files
        self.history_file = self.download_dir / "download_history.json"

        # Load existing downloads
        self.downloaded_ids = self._load_downloaded_ids()
        self.stats = {"downloaded": 0, "skipped": 0, "failed": 0}

        self.logger.info(f"Download directory: {self.download_dir}")
        self.logger.info(f"Max papers per category: {self.max_papers_per_category} ({max_pages} pages × {papers_per_page})")
        self.logger.info(f"Previously downloaded: {len(self.downloaded_ids)} papers")
        self.logger.info(f"Early stop threshold: {early_stop_threshold} consecutive existing papers")

    def _load_downloaded_ids(self) -> Set[str]:
        """Load set of already downloaded arXiv IDs from files and tracking"""
        downloaded_ids = set()

        # Load from tracking file
        if self.history_file.exists():
            try:
                with open(self.history_file, "r") as f:
                    data = json.load(f)
                    downloaded_ids = set(data.get("downloaded_ids", []))
            except Exception as e:
                self.logger.warning(f"Failed to load history file: {e}")

        # Scan directory for existing PDFs
        for pdf_file in self.download_dir.glob("*.pdf"):
            match = re.search(r"(\d{4}\.\d{4,5})", pdf_file.stem)
            if match:
                downloaded_ids.add(match.group(1))

        # Load from master exclusion list (prevents re-downloading archived/deleted papers)
        master_exclusion = Path("master_paper_exclusion_list.json")
        if master_exclusion.exists():
            try:
                with open(master_exclusion) as f:
                    master_data = json.load(f)
                    excluded_ids = set(master_data.get("paper_ids", []))
                    # Filter for arXiv IDs only (format: 2401.12345)
                    arxiv_excluded = {pid for pid in excluded_ids if re.match(r'\d{4}\.\d{4,5}', pid)}
                    downloaded_ids.update(arxiv_excluded)
                    self.logger.info(f"Loaded {len(arxiv_excluded)} arXiv IDs from master exclusion list")
            except Exception as e:
                self.logger.warning(f"Failed to load master exclusion list: {e}")

        return downloaded_ids

    def _save_history(self):
        """Save download history"""
        try:
            with open(self.history_file, "w") as f:
                json.dump({
                    "downloaded_ids": sorted(list(self.downloaded_ids)),
                    "last_update": datetime.now().isoformat(),
                    "stats": self.stats
                }, f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save history: {e}")

    def _extract_arxiv_id(self, entry_id: str) -> str:
        """Extract clean arxiv ID from entry"""
        arxiv_id = entry_id.split("/")[-1]
        return re.sub(r"v\d+$", "", arxiv_id)

    def _create_filename(self, title: str, arxiv_id: str) -> str:
        """Create safe filename from title and ID"""
        safe_title = re.sub(r'[<>:"/\\|?*]', "_", title)
        safe_title = re.sub(r"\s+", "_", safe_title)[:80]
        return f"{arxiv_id}_{safe_title}.pdf"

    def _download_paper(self, result) -> bool:
        """Download a single paper"""
        arxiv_id = self._extract_arxiv_id(result.entry_id)

        # Skip if already downloaded
        if arxiv_id in self.downloaded_ids:
            self.stats["skipped"] += 1
            return True

        filename = self._create_filename(result.title, arxiv_id)
        filepath = self.download_dir / filename

        # Check if file exists
        if filepath.exists():
            self.logger.info(f"✓ File exists: {filename}")
            self.downloaded_ids.add(arxiv_id)
            self.stats["skipped"] += 1
            return True

        # Download PDF
        self.logger.info(f"Downloading: {result.title[:60]}... (ID: {arxiv_id})")

        try:
            result.download_pdf(dirpath=str(self.download_dir), filename=filename)

            # Verify download
            if filepath.exists() and filepath.stat().st_size > 1000:
                size_mb = filepath.stat().st_size / (1024 * 1024)
                self.logger.info(f"✓ Downloaded: {filename} ({size_mb:.1f} MB)")
                self.downloaded_ids.add(arxiv_id)
                self.stats["downloaded"] += 1
                return True
            else:
                self.logger.error(f"✗ Download failed: {filename}")
                if filepath.exists():
                    filepath.unlink()
                self.stats["failed"] += 1
                return False

        except Exception as e:
            self.logger.error(f"✗ Error downloading {arxiv_id}: {e}")
            if filepath.exists():
                filepath.unlink()
            self.stats["failed"] += 1
            return False

    def download_category(self, category: str, update_mode: bool = False, early_stop_threshold: int = 10) -> bool:
        """
        Download first 5 pages from a single category

        Args:
            category: arXiv category (e.g., 'q-fin.CP')
            update_mode: If True, check for new papers (skip existing)
            early_stop_threshold: Skip to next category after N consecutive existing papers (default: 10)

        Returns:
            True if category completed successfully
        """
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"CATEGORY: {category} | Mode: {'UPDATE' if update_mode else 'DOWNLOAD'}")
        if update_mode:
            self.logger.info(f"Early stop: Will skip after {early_stop_threshold} consecutive existing papers")
        self.logger.info(f"{'='*80}")

        category_downloaded = 0
        category_skipped = 0
        consecutive_skips = 0

        try:
            for page in range(self.max_pages):
                offset = page * self.papers_per_page
                self.logger.info(f"\n--- Page {page+1}/{self.max_pages} ---")

                # Search arXiv
                search = arxiv.Search(
                    query=f"cat:{category}",
                    max_results=self.papers_per_page,
                    sort_by=arxiv.SortCriterion.SubmittedDate,
                    sort_order=arxiv.SortOrder.Descending,
                )

                # Get results for this page
                client = arxiv.Client()
                results = list(client.results(search, offset=offset))

                if not results:
                    self.logger.info("No more papers found")
                    break

                self.logger.info(f"Found {len(results)} papers")

                # Download each paper
                page_new = 0
                page_skip = 0

                for result in results:
                    arxiv_id = self._extract_arxiv_id(result.entry_id)
                    was_downloaded = arxiv_id in self.downloaded_ids

                    success = self._download_paper(result)

                    if success and not was_downloaded:
                        page_new += 1
                        consecutive_skips = 0
                    elif success and was_downloaded:
                        page_skip += 1
                        consecutive_skips += 1

                        # Early stop check (only in update mode)
                        if update_mode and consecutive_skips >= early_stop_threshold:
                            self.logger.info(f"⏭️  EARLY STOP: {consecutive_skips} consecutive papers already downloaded")
                            self.logger.info("⏭️  Skipping to next category (already up-to-date)")
                            self._save_history()
                            return True

                    # Save every 10 papers
                    if (page_new + page_skip) % 10 == 0:
                        self._save_history()

                    # Rate limiting
                    time.sleep(3)

                category_downloaded += page_new
                category_skipped += page_skip

                self.logger.info(f"Page {page+1} complete: {page_new} new, {page_skip} skipped")
                self._save_history()

                # Inter-page delay
                if page < self.max_pages - 1:
                    time.sleep(10)

            self.logger.info(f"✓ Category {category} complete: {category_downloaded} new, {category_skipped} skipped")
            return True

        except Exception as e:
            self.logger.error(f"✗ Category {category} failed: {e}")
            return False

    def download_all(self, update_mode: bool = False):
        """Download papers from all categories"""
        self.logger.info("="*80)
        self.logger.info(f"STARTING {'UPDATE' if update_mode else 'DOWNLOAD'} - {len(self.CATEGORIES)} categories")
        self.logger.info("="*80)

        for i, category in enumerate(self.CATEGORIES):
            self.logger.info(f"\n{'='*80}\nCATEGORY {i+1}/{len(self.CATEGORIES)}: {category}\n{'='*80}")

            self.download_category(category, update_mode=update_mode, early_stop_threshold=self.early_stop_threshold)

            # Inter-category delay
            if i < len(self.CATEGORIES) - 1:
                time.sleep(30)

        # Final summary
        self.logger.info("\n" + "="*80)
        self.logger.info("DOWNLOAD COMPLETE")
        self.logger.info("="*80)
        self.logger.info(f"New downloads: {self.stats['downloaded']}")
        self.logger.info(f"Skipped (existing): {self.stats['skipped']}")
        self.logger.info(f"Failed: {self.stats['failed']}")
        self.logger.info(f"Total papers tracked: {len(self.downloaded_ids)}")

    def cleanup(self):
        """Save final state"""
        self._save_history()


def main():
    parser = argparse.ArgumentParser(
        description="Download papers from arXiv quantitative finance categories (first 5 pages each)"
    )

    parser.add_argument(
        "--download-dir",
        "-d",
        default="./arxiv_papers",
        help="Download directory",
    )
    parser.add_argument(
        "--max-pages",
        "-p",
        type=int,
        default=5,
        help="Maximum pages per category (default: 5)",
    )
    parser.add_argument(
        "--update",
        "-u",
        action="store_true",
        help="Update mode: check for new papers (stops when finding existing papers)",
    )
    parser.add_argument(
        "--category",
        "-c",
        help="Download single category (e.g., q-fin.CP)",
    )
    parser.add_argument(
        "--early-stop",
        "-e",
        type=int,
        default=10,
        help="Skip to next category after N consecutive existing papers (default: 10, use in update mode)",
    )

    args = parser.parse_args()

    # Verify volume is mounted
    download_path = Path(args.download_dir)
    if str(download_path).startswith("."):
        if not Path(".").exists():
            print("ERROR: . is not mounted!")
            print("Please mount the DATA volume or use -d flag to specify different directory")
            sys.exit(1)
        print("✓ . is mounted")

    # Create downloader
    downloader = ArxivDownloader(
        download_dir=args.download_dir,
        max_pages=args.max_pages,
        early_stop_threshold=args.early_stop,
    )

    try:
        if args.category:
            # Download single category
            if args.category not in ArxivDownloader.CATEGORIES:
                print(f"Error: Invalid category '{args.category}'")
                print(f"Valid categories: {ArxivDownloader.CATEGORIES}")
                sys.exit(1)

            downloader.download_category(args.category, update_mode=args.update, early_stop_threshold=args.early_stop)
        else:
            # Download all categories
            downloader.download_all(update_mode=args.update)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        downloader.cleanup()


if __name__ == "__main__":
    main()
