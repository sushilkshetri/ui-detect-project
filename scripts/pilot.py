"""
Week 9, first task: run the collector over 20 domains and see how many work.

The number this prints is what the full crawl target should be based on.
If it comes back low, reduce the 700 target and say so in the report.
"""

from collect import collect

PILOT = [
    "https://en.wikipedia.org",
    "https://github.com",
    "https://stackoverflow.com",
    "https://news.ycombinator.com",
    "https://www.bbc.com",
    "https://arxiv.org",
    "https://pypi.org",
    "https://www.gov.uk",
    "https://developer.mozilla.org",
    "https://www.imdb.com",
    "https://www.w3schools.com",
    "https://www.ted.com",
    "https://www.nasa.gov",
    "https://www.kaggle.com",
    "https://www.coursera.org",
    "https://openlibrary.org",
    "https://www.ycombinator.com",
    "https://www.cbc.ca",
    "https://www.python.org",
    "https://www.mozilla.org",
]

if __name__ == "__main__":
    collect(PILOT)
